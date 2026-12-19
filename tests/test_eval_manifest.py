import json
import wave

import pytest

from evaluation import manifest


def _wav(path, seconds=0.1, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(b"\x01\x00" * int(rate * seconds) * channels if width == 2 else b"\x01" * 100)
    return path


def _write(tmp_path, clips):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"clips": clips}))
    return path


def _clip(tmp_path, name, language="en", reference="hello there", **overrides):
    _wav(tmp_path / f"{name}.wav")
    clip = {"file": f"{name}.wav", "language": language, "reference": reference, "consent": True}
    clip.update(overrides)
    return clip


def _corpus(tmp_path, en, ru, non_speech=0):
    clips = [_clip(tmp_path, f"en{i}", "en", f"english words {i}") for i in range(en)]
    clips += [_clip(tmp_path, f"ru{i}", "ru", f"русские слова {i}") for i in range(ru)]
    clips += [_clip(tmp_path, f"ns{i}", "en", "", category="non_speech") for i in range(non_speech)]
    return manifest.load_manifest(_write(tmp_path, clips))


def test_valid_manifest_loads_with_pcm_audio(tmp_path):
    corpus = _corpus(tmp_path, 1, 1)
    assert [s.language for s in corpus.samples] == ["en", "ru"]
    assert len(corpus.samples[0].pcm()) == 3200
    assert len(corpus.fingerprint) == 64


def test_existing_style_english_only_fixture_with_empty_references_is_rejected(tmp_path):
    clips = [_clip(tmp_path, f"c{i}", reference="") for i in range(10)]
    with pytest.raises(manifest.ManifestError, match="reference"):
        manifest.load_manifest(_write(tmp_path, clips))


def test_whitespace_or_punctuation_only_reference_is_empty(tmp_path):
    for ref in ("   ", "...", "—"):
        with pytest.raises(manifest.ManifestError, match="reference"):
            manifest.load_manifest(_write(tmp_path, [_clip(tmp_path, "a", reference=ref)]))


def test_english_only_corpus_has_insufficient_language_coverage(tmp_path):
    corpus = _corpus(tmp_path, 25, 0)
    with pytest.raises(manifest.ManifestError, match="ru"):
        manifest.require_coverage(corpus)


def test_each_language_needs_the_minimum_sample_count(tmp_path):
    corpus = _corpus(tmp_path, 25, 19, 10)
    with pytest.raises(manifest.ManifestError, match="ru"):
        manifest.require_coverage(corpus)


def test_the_per_language_floor_cannot_be_lowered_to_bypass_coverage(tmp_path):
    corpus = _corpus(tmp_path, 3, 3, 10)
    for minimum in (0, 1, 5, 19):
        with pytest.raises(manifest.ManifestError, match="floor"):
            manifest.require_coverage(corpus, min_per_language=minimum)


def test_sufficient_corpus_with_non_speech_clips_passes_coverage(tmp_path):
    manifest.require_coverage(_corpus(tmp_path, 20, 20, 10))


def test_a_corpus_without_enough_non_speech_clips_is_insufficient(tmp_path):
    with pytest.raises(manifest.ManifestError, match="non-speech"):
        manifest.require_coverage(_corpus(tmp_path, 20, 20, 9))


def test_non_speech_clips_do_not_count_towards_language_coverage(tmp_path):
    corpus = _corpus(tmp_path, 20, 0, 30)
    with pytest.raises(manifest.ManifestError, match="ru"):
        manifest.require_coverage(corpus)


def test_empty_reference_is_allowed_only_for_explicit_non_speech_clips(tmp_path):
    corpus = _corpus(tmp_path, 1, 0, 1)
    assert [s.category for s in corpus.samples] == ["speech", "non_speech"]
    assert corpus.samples[1].reference == ""


def test_non_speech_clip_must_not_carry_a_reference(tmp_path):
    clip = _clip(tmp_path, "a", reference="words", category="non_speech")
    with pytest.raises(manifest.ManifestError, match="non_speech"):
        manifest.load_manifest(_write(tmp_path, [clip]))


def test_unknown_category_is_rejected(tmp_path):
    with pytest.raises(manifest.ManifestError, match="category"):
        manifest.load_manifest(_write(tmp_path, [_clip(tmp_path, "a", category="music")]))


@pytest.mark.parametrize("language", ["da", "de", "auto", "EN", ""])
def test_only_english_and_russian_are_accepted(tmp_path, language):
    with pytest.raises(manifest.ManifestError, match="language"):
        manifest.load_manifest(_write(tmp_path, [_clip(tmp_path, "a", language=language)]))


@pytest.mark.parametrize("consent", [False, None, "yes", 1])
def test_each_clip_needs_explicit_boolean_consent(tmp_path, consent):
    with pytest.raises(manifest.ManifestError, match="consent"):
        manifest.load_manifest(_write(tmp_path, [_clip(tmp_path, "a", consent=consent)]))


def test_remote_audio_references_are_rejected_so_nothing_is_uploaded_or_fetched(tmp_path):
    with pytest.raises(manifest.ManifestError, match="local"):
        manifest.load_manifest(_write(tmp_path, [_clip(tmp_path, "a", file="https://example.com/a.wav")]))


def test_missing_audio_file_is_rejected(tmp_path):
    clip = _clip(tmp_path, "a", file="nope.wav")
    with pytest.raises(manifest.ManifestError, match="audio"):
        manifest.load_manifest(_write(tmp_path, [clip]))


@pytest.mark.parametrize("kwargs", [{"rate": 44100}, {"channels": 2}])
def test_audio_must_be_16khz_mono_16bit(tmp_path, kwargs):
    _wav(tmp_path / "bad.wav", **kwargs)
    clip = {"file": "bad.wav", "language": "en", "reference": "hi", "consent": True}
    with pytest.raises(manifest.ManifestError, match="16 kHz"):
        manifest.load_manifest(_write(tmp_path, [clip]))


def test_duplicate_audio_entries_are_rejected(tmp_path):
    clip = _clip(tmp_path, "a")
    with pytest.raises(manifest.ManifestError, match="duplicate"):
        manifest.load_manifest(_write(tmp_path, [clip, dict(clip)]))


def test_empty_or_malformed_manifest_is_rejected(tmp_path):
    for body in ('{"clips": []}', "[]", "not json"):
        path = tmp_path / "m.json"
        path.write_text(body)
        with pytest.raises(manifest.ManifestError):
            manifest.load_manifest(path)


def test_fingerprint_changes_when_a_reference_changes(tmp_path):
    first = _corpus(tmp_path, 1, 1).fingerprint
    clips = [_clip(tmp_path, "en0", "en", "english words CHANGED"), _clip(tmp_path, "ru0", "ru", "русские слова 0")]
    second = manifest.load_manifest(_write(tmp_path, clips)).fingerprint
    assert first != second
