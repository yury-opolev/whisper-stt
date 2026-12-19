"""Optional CTranslate2 (faster-whisper) engine: same checkpoint, CUDA, FP16.

An adapter, not a second model: it serves the same TranscriptionEngine contract as
WhisperEngine behind the same S1 scheduler, with the same 16 kHz PCM input, silence
gate, auto/explicit language handling, ignored prompt and (text, tokens) results.
Exactly one model is resident. There is no CPU or other-backend fallback: if the
converted weights or CUDA are unavailable, construction raises.

faster_whisper is imported only by the default factory, so tests and the default
image never need it.
"""
import gc
import logging
import os
import threading
import time

import backend as backend_config
import config
from audio import is_silent, pcm16_to_float32
from engine import is_fatal_cuda_error, should_exit_on_load_failure

log = logging.getLogger("ct2_engine")


def _faster_whisper_factory(model_dir: str, device: str, compute_type: str):
    import ctranslate2
    from faster_whisper import WhisperModel

    if device == "cuda" and ctranslate2.get_cuda_device_count() < 1:
        raise RuntimeError("CTranslate2 backend requires a CUDA device; none is visible")
    return WhisperModel(model_dir, device=device, compute_type=compute_type, local_files_only=True)


def _exit_soon() -> None:
    timer = threading.Timer(1.0, lambda: os._exit(1))
    timer.daemon = True
    timer.start()


# Explicit single-pass greedy decoding, matching the Transformers pipeline: no beam search,
# no temperature fallback, no previous-text conditioning and none of faster-whisper's
# implicit no-speech / compression / log-prob filtering (the baseline applies none).
DECODING_SETTINGS = {
    "beam_size": 1,
    "best_of": 1,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "compression_ratio_threshold": None,
    "log_prob_threshold": None,
    "no_speech_threshold": None,
}


class Ct2WhisperEngine:
    backend = "ctranslate2"
    device = "cuda"
    compute_type = backend_config.CT2_COMPUTE_TYPE
    decoding_settings = dict(DECODING_SETTINGS)

    def __init__(self, model_dir, revision, model_factory, idle_unload_seconds=0,
                 clock=time.monotonic, exit_fn=_exit_soon):
        self.model_revision = revision
        self._model_dir = model_dir
        self._factory = model_factory
        self._idle_unload_seconds = idle_unload_seconds
        self._clock = clock
        self._exit_fn = exit_fn
        self._model = None
        self._lock = threading.Lock()
        self._last_used = clock()
        self._load_error = None
        self._fatal_error = None
        self._ever_loaded = False
        self._exit_scheduled = False
        with self._lock:
            self._load_locked()
        if idle_unload_seconds > 0:
            threading.Thread(target=self._reaper, name="idle-unload", daemon=True).start()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self):
        return self._load_error

    @property
    def fatal_error(self):
        return self._fatal_error

    @property
    def healthy(self) -> bool:
        return self._load_error is None and self._fatal_error is None

    def unload_if_idle(self) -> None:
        with self._lock:
            idle = self._clock() - self._last_used
            if self._model is not None and idle >= self._idle_unload_seconds:
                self._model = None
                gc.collect()
                log.info("ct2 model unloaded (idle %ds)", self._idle_unload_seconds)

    def _reaper(self) -> None:
        while True:
            time.sleep(60)
            self.unload_if_idle()

    def _load_locked(self) -> None:
        if self._model is not None:
            return
        try:
            self._model = self._factory(self._model_dir, self.device, self.compute_type)
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            if is_fatal_cuda_error(exc):
                self._fatal_error = self._load_error
            log.error("ct2 model load FAILED: %s", self._load_error)
            raise
        self._load_error = None
        self._ever_loaded = True

    def _decode(self, pcm: bytes, language: str, word_ts: bool):
        # Silence/non-speech must not reach (or wake) the model: it hallucinates stock phrases.
        if len(pcm) < 2 or is_silent(pcm, config.SILENCE_RMS_THRESHOLD):
            return None
        audio = pcm16_to_float32(pcm)
        kwargs = {
            "task": "transcribe",
            "language": None if not language or language == "auto" else language,
            "word_timestamps": word_ts,
            **DECODING_SETTINGS,
        }
        with self._lock:
            if self._fatal_error:
                raise RuntimeError(f"engine has a fatal CUDA error: {self._fatal_error}")
            try:
                self._load_locked()
            except Exception:
                self._exit_if_unrecoverable()
                raise
            self._last_used = self._clock()
            return self._run_model(audio, kwargs)

    def _run_model(self, audio, kwargs):
        try:
            segments, _ = self._model.transcribe(audio, **kwargs)
            return list(segments)
        except Exception as exc:
            if is_fatal_cuda_error(exc):
                self._fatal_error = f"{type(exc).__name__}: {exc}"
                log.critical("ct2 inference hit a FATAL CUDA error: %s", self._fatal_error)
                self._exit_if_unrecoverable()
            raise

    def _exit_if_unrecoverable(self) -> None:
        if self._exit_scheduled or not should_exit_on_load_failure(
            self._ever_loaded, config.EXIT_ON_LOAD_FAILURE
        ):
            return
        self._exit_scheduled = True
        self._exit_fn()

    def transcribe(self, pcm: bytes, language: str, prompt: str | None) -> str | None:
        segments = self._decode(pcm, language, word_ts=False)
        return _join(segments) if segments else None

    def transcribe_detailed(
        self, pcm: bytes, language: str, prompt: str | None
    ) -> tuple[str | None, list[tuple[str, int, int]]]:
        segments = self._decode(pcm, language, word_ts=True)
        text = _join(segments) if segments else None
        if text is None:
            return None, []
        tokens = [
            (w.word, int(w.start * 1000), int(w.end * 1000))
            for seg in segments
            for w in (getattr(seg, "words", None) or [])
        ]
        return text, tokens


def _join(segments) -> str | None:
    text = "".join(seg.text for seg in segments).strip()
    return text or None


def build_ct2_engine(model_factory=_faster_whisper_factory) -> Ct2WhisperEngine:
    meta = backend_config.load_ct2_metadata(config.CT2_MODEL_DIR)
    backend_config.validate_ct2_metadata(meta, config.MODEL_ID, config.MODEL_REVISION)
    return Ct2WhisperEngine(
        config.CT2_MODEL_DIR,
        config.MODEL_REVISION,
        model_factory,
        idle_unload_seconds=config.IDLE_UNLOAD_SECONDS,
    )
