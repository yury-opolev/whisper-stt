from types import SimpleNamespace

import numpy as np
import pytest

import ct2_engine

REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def _pcm(amplitude=0.2, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return (np.sin(2 * np.pi * 220 * t) * amplitude * 32767).astype("<i2").tobytes()


def _segment(text, words=()):
    return SimpleNamespace(
        text=text,
        words=[SimpleNamespace(word=w, start=s, end=e) for (w, s, e) in words],
    )


class FakeModel:
    def __init__(self, segments=None, error=None):
        self.segments = segments if segments is not None else [_segment(" hello world")]
        self.error = error
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        if self.error:
            raise self.error
        return iter(self.segments), SimpleNamespace(language="en")


class Factory:
    def __init__(self, model=None, fail=None):
        self.model = model or FakeModel()
        self.fail = fail
        self.calls = []

    def __call__(self, model_dir, device, compute_type):
        self.calls.append((model_dir, device, compute_type))
        if self.fail:
            raise self.fail
        return self.model


def _engine(factory=None, **kwargs):
    factory = factory or Factory()
    return ct2_engine.Ct2WhisperEngine(
        "/models/ct2", REVISION, factory, **kwargs
    ), factory


def test_loads_one_model_on_cuda_fp16_with_no_fallback():
    engine, factory = _engine()
    assert factory.calls == [("/models/ct2", "cuda", "float16")]
    assert (engine.device, engine.backend, engine.compute_type) == ("cuda", "ctranslate2", "float16")
    assert engine.model_loaded and engine.healthy


def test_load_failure_surfaces_and_never_pretends_ready():
    factory = Factory(fail=RuntimeError("no CUDA device"))
    with pytest.raises(RuntimeError):
        _engine(factory)
    assert len(factory.calls) == 1


def test_silence_is_gated_without_touching_the_model():
    engine, factory = _engine()
    assert engine.transcribe(_pcm(amplitude=0.0001), "auto", None) is None
    assert engine.transcribe_detailed(b"", "auto", None) == (None, [])
    assert factory.model.calls == []


def test_plain_transcribe_decodes_float32_16k_with_greedy_task_transcribe():
    engine, factory = _engine()
    assert engine.transcribe(_pcm(), "auto", "ignored prompt") == "hello world"
    audio, kwargs = factory.model.calls[0]
    assert audio.dtype == np.float32 and audio.shape == (16000,)
    assert kwargs["task"] == "transcribe"
    assert kwargs["beam_size"] == 1
    assert kwargs["word_timestamps"] is False


def test_prompt_is_ignored_exactly_like_the_transformers_engine():
    engine, factory = _engine()
    engine.transcribe_detailed(_pcm(), "en", "committed words so far")
    _, kwargs = factory.model.calls[0]
    assert not {"initial_prompt", "prefix", "hotwords"} & set(kwargs)


def test_auto_language_lets_the_model_detect_and_explicit_language_is_forced():
    engine, factory = _engine()
    engine.transcribe(_pcm(), "auto", None)
    engine.transcribe(_pcm(), "ru", None)
    assert factory.model.calls[0][1]["language"] is None
    assert factory.model.calls[1][1]["language"] == "ru"


def test_detailed_returns_word_timestamps_in_milliseconds():
    model = FakeModel([_segment(" hello world", [(" hello", 0.0, 0.5), (" world", 0.52, 1.0004)])])
    engine, _ = _engine(Factory(model))
    text, tokens = engine.transcribe_detailed(_pcm(), "auto", None)
    assert text == "hello world"
    assert tokens == [(" hello", 0, 500), (" world", 520, 1000)]
    assert model.calls[0][1]["word_timestamps"] is True


def test_empty_decoded_text_is_no_speech():
    engine, _ = _engine(Factory(FakeModel([_segment("  ")])))
    assert engine.transcribe(_pcm(), "auto", None) is None
    assert engine.transcribe_detailed(_pcm(), "auto", None) == (None, [])


def test_segments_are_joined_across_the_whole_utterance():
    engine, _ = _engine(Factory(FakeModel([_segment(" one"), _segment(" two")])))
    assert engine.transcribe(_pcm(), "auto", None) == "one two"


def test_fatal_cuda_error_marks_the_engine_unhealthy():
    exits = []
    model = FakeModel(error=RuntimeError("CUDA error: unknown error"))
    engine, _ = _engine(Factory(model), exit_fn=lambda: exits.append(1))
    with pytest.raises(RuntimeError):
        engine.transcribe(_pcm(), "auto", None)
    assert engine.fatal_error and not engine.healthy
    assert exits == [1]


def test_out_of_memory_is_not_fatal():
    model = FakeModel(error=RuntimeError("CUDA out of memory"))
    engine, _ = _engine(Factory(model), exit_fn=lambda: pytest.fail("must not exit"))
    with pytest.raises(RuntimeError):
        engine.transcribe(_pcm(), "auto", None)
    assert engine.fatal_error is None and engine.healthy


def test_idle_unload_releases_the_model_and_the_next_request_reloads_it():
    now = [0.0]
    engine, factory = _engine(idle_unload_seconds=60, clock=lambda: now[0])
    now[0] = 61.0
    engine.unload_if_idle()
    assert not engine.model_loaded and engine.healthy
    assert engine.transcribe(_pcm(amplitude=0.0001), "auto", None) is None
    assert not engine.model_loaded
    assert engine.transcribe(_pcm(), "auto", None) == "hello world"
    assert engine.model_loaded and len(factory.calls) == 2


def test_reload_failure_after_idle_unload_records_error_and_exits_for_restart():
    now = [0.0]
    exits = []
    engine, factory = _engine(idle_unload_seconds=60, clock=lambda: now[0], exit_fn=lambda: exits.append(1))
    now[0] = 61.0
    engine.unload_if_idle()
    factory.fail = RuntimeError("CUDA error: unknown error")
    with pytest.raises(RuntimeError):
        engine.transcribe(_pcm(), "auto", None)
    assert engine.load_error and not engine.healthy
    assert exits == [1]


def test_reports_the_pinned_revision_it_was_built_from():
    engine, _ = _engine()
    assert engine.model_revision == REVISION


def _write_meta(path, **overrides):
    import json

    meta = {
        "format": 1,
        "backend": "ctranslate2",
        "modelId": "openai/whisper-large-v3-turbo",
        "revision": REVISION,
        "computeType": "float16",
        "ctranslate2Version": "4.9.4",
    }
    meta.update(overrides)
    (path / "cortex-ct2.json").write_text(json.dumps(meta))


def test_build_refuses_weights_converted_from_another_revision_without_loading(tmp_path, monkeypatch):
    import backend
    import config

    _write_meta(tmp_path, revision="0" * 40)
    monkeypatch.setattr(config, "CT2_MODEL_DIR", str(tmp_path))
    factory = Factory()
    with pytest.raises(backend.BackendConfigError):
        ct2_engine.build_ct2_engine(factory)
    assert factory.calls == []


def test_build_loads_validated_weights_from_the_baked_directory(tmp_path, monkeypatch):
    import config

    _write_meta(tmp_path)
    monkeypatch.setattr(config, "CT2_MODEL_DIR", str(tmp_path))
    factory = Factory()
    engine = ct2_engine.build_ct2_engine(factory)
    assert factory.calls == [(str(tmp_path), "cuda", "float16")]
    assert engine.model_revision == REVISION


GREEDY_BASELINE = {
    "beam_size": 1,
    "best_of": 1,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "compression_ratio_threshold": None,
    "log_prob_threshold": None,
    "no_speech_threshold": None,
}


def test_decoding_is_explicitly_the_transformers_greedy_single_pass():
    engine, factory = _engine()
    engine.transcribe_detailed(_pcm(), "auto", None)
    _, kwargs = factory.model.calls[0]
    assert {k: kwargs[k] for k in GREEDY_BASELINE} == GREEDY_BASELINE


def test_decoding_settings_are_recorded_on_the_engine():
    engine, _ = _engine()
    assert engine.decoding_settings == GREEDY_BASELINE


@pytest.mark.parametrize(
    "message",
    [
        "CUDA failed with error unknown error",
        "RuntimeError: CUDA failed with error unknown error",
        "cuda failed with error an illegal memory access was encountered",
    ],
)
def test_real_ct2_cuda_failure_is_sticky_fatal_and_exits_once(message):
    exits = []
    model = FakeModel(error=RuntimeError(message))
    engine, _ = _engine(Factory(model), exit_fn=lambda: exits.append(1))
    with pytest.raises(RuntimeError):
        engine.transcribe(_pcm(), "auto", None)
    assert engine.fatal_error and not engine.healthy
    with pytest.raises(RuntimeError):
        engine.transcribe(_pcm(), "auto", None)
    assert len(model.calls) == 1
    assert exits == [1]


def test_ct2_out_of_memory_wording_is_checked_first_and_never_fatal():
    model = FakeModel(error=RuntimeError("CUDA failed with error out of memory"))
    engine, _ = _engine(Factory(model), exit_fn=lambda: pytest.fail("must not exit"))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            engine.transcribe(_pcm(), "auto", None)
    assert engine.fatal_error is None and engine.healthy and len(model.calls) == 2


def test_fatal_cuda_failure_while_reloading_is_also_sticky_fatal():
    now = [0.0]
    exits = []
    engine, factory = _engine(idle_unload_seconds=60, clock=lambda: now[0], exit_fn=lambda: exits.append(1))
    now[0] = 61.0
    engine.unload_if_idle()
    factory.fail = RuntimeError("CUDA failed with error unknown error")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            engine.transcribe(_pcm(), "auto", None)
    assert engine.fatal_error and exits == [1]
    assert len(factory.calls) == 2
