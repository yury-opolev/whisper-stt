"""Locally supplied, consented WAV + true-reference corpus. Nothing here uploads audio.

Manifest JSON: {"clips": [{"file", "language": "en"|"ru", "reference", "consent": true,
"category": "speech"|"non_speech"}]}. `category` defaults to speech. Only explicit non_speech
clips (silence/noise, used to measure hallucination) may, and must, have an empty reference.
Relative `file` paths resolve against the manifest directory. References must be the
true words spoken, written by a person; this loader cannot verify that, but it rejects
empty references and never accepts engine output as a reference.
"""
import hashlib
import json
import wave
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("en", "ru")
FLOOR_PER_LANGUAGE = 20
MIN_PER_LANGUAGE = FLOOR_PER_LANGUAGE
MIN_NON_SPEECH = 10
CATEGORIES = ("speech", "non_speech")
_RATE, _WIDTH, _CHANNELS = 16000, 2, 1


class ManifestError(ValueError):
    """The corpus cannot support an honest comparison."""


@dataclass(frozen=True)
class Sample:
    language: str | None
    wav_path: Path
    reference: str
    category: str = "speech"

    def pcm(self) -> bytes:
        with wave.open(str(self.wav_path), "rb") as handle:
            return handle.readframes(handle.getnframes())


@dataclass(frozen=True)
class Corpus:
    samples: tuple[Sample, ...]
    fingerprint: str


def _read_clips(path: Path) -> list:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"manifest unreadable: {exc}") from exc
    clips = data.get("clips") if isinstance(data, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ManifestError("manifest must contain a non-empty clips list")
    return clips


def _check_audio(wav: Path) -> None:
    if not wav.is_file():
        raise ManifestError("audio file missing for a clip")
    try:
        with wave.open(str(wav), "rb") as handle:
            ok = (handle.getframerate(), handle.getsampwidth(), handle.getnchannels()) == (_RATE, _WIDTH, _CHANNELS)
            frames = handle.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ManifestError(f"audio is not a readable WAV: {exc}") from exc
    if not ok or frames == 0:
        raise ManifestError("audio must be non-empty 16 kHz mono 16-bit PCM WAV")


def _language_and_reference(clip: dict, category: str) -> tuple:
    language, reference = clip.get("language"), clip.get("reference", "")
    if category == "non_speech":
        if language is not None and language not in LANGUAGES:
            raise ManifestError(f"clip language must be one of {LANGUAGES}")
        if reference not in ("", None):
            raise ManifestError("a non_speech clip must have an empty reference")
        return language, ""
    if language not in LANGUAGES:
        raise ManifestError(f"clip language must be one of {LANGUAGES}")
    if not isinstance(reference, str) or not any(c.isalnum() for c in reference):
        raise ManifestError("every clip needs a non-empty true reference")
    return language, reference


def _parse_clip(clip, base: Path) -> Sample:
    if not isinstance(clip, dict):
        raise ManifestError("each clip must be an object")
    category = clip.get("category", "speech")
    if category not in CATEGORIES:
        raise ManifestError(f"clip category must be one of {CATEGORIES}")
    if clip.get("consent") is not True:
        raise ManifestError("every clip needs consent: true")
    language, reference = _language_and_reference(clip, category)
    name = str(clip.get("file", ""))
    if "://" in name or not name:
        raise ManifestError("audio must be a local file path")
    wav = (base / name).resolve()
    _check_audio(wav)
    return Sample(language, wav, reference.strip(), category)


def _fingerprint(samples) -> str:
    digest = hashlib.sha256()
    parts = sorted(
        (s.category, s.language or "", hashlib.sha256(s.wav_path.read_bytes()).hexdigest(), s.reference) for s in samples
    )
    for part in parts:
        digest.update("\x1f".join(part).encode("utf-8") + b"\x1e")
    return digest.hexdigest()


def load_manifest(path) -> Corpus:
    path = Path(path)
    samples = [_parse_clip(clip, path.parent) for clip in _read_clips(path)]
    if len({s.wav_path for s in samples}) != len(samples):
        raise ManifestError("duplicate audio entries")
    return Corpus(tuple(samples), _fingerprint(samples))


def require_coverage(
    corpus: Corpus, min_per_language: int = MIN_PER_LANGUAGE, min_non_speech: int = MIN_NON_SPEECH
) -> None:
    if min_per_language < FLOOR_PER_LANGUAGE:
        raise ManifestError(f"per-language minimum cannot be below the floor of {FLOOR_PER_LANGUAGE}")
    for language in LANGUAGES:
        count = sum(1 for s in corpus.samples if s.category == "speech" and s.language == language)
        if count < min_per_language:
            raise ManifestError(
                f"insufficient {language} coverage: {count} clips, need at least {min_per_language}"
            )
    non_speech = sum(1 for s in corpus.samples if s.category == "non_speech")
    if non_speech < min_non_speech:
        raise ManifestError(f"insufficient non-speech coverage: {non_speech} clips, need at least {min_non_speech}")