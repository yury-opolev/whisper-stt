import array
import json
import math
import wave

import pytest

from evaluation import manifest
from scripts import build_synthetic_corpus as corpus


def _tone(rate, seconds=0.5, hz=440.0):
    samples = [0.3 * math.sin(2 * math.pi * hz * i / rate) for i in range(int(rate * seconds))]
    return corpus.to_pcm16(samples).tobytes(), rate


def _rms(samples):
    return math.sqrt(sum((s / 32767) ** 2 for s in samples) / len(samples))


def test_sentence_sets_exceed_the_gate_floor_and_spell_numbers_as_words():
    for sentences in (corpus.EN_SENTENCES, corpus.RU_SENTENCES):
        assert len(sentences) >= 24 and len(set(sentences)) == len(sentences)
        assert not any(ch.isdigit() for s in sentences for ch in s)
    assert len(corpus.NOISE_CLIPS) >= 12


def test_resample_scales_length_and_keeps_a_constant_signal():
    flat = array.array("h", [1000] * 2400)
    out = corpus.resample_pcm16(flat, 24000, 16000)
    assert len(out) == 1600 and set(out) == {1000}
    assert corpus.resample_pcm16(flat, 16000, 16000) == flat


@pytest.mark.parametrize("kind", ["white", "pink", "brown", "hum50", "hum60", "clicks"])
def test_noise_is_deterministic_and_scaled_to_the_requested_level(kind):
    first = corpus.noise(kind, 1.0, 0.02, seed=7)
    assert len(first) == corpus.RATE and first == corpus.noise(kind, 1.0, 0.02, seed=7)
    assert _rms(first) == pytest.approx(0.02, rel=0.05)


def test_silence_is_digital_zero_and_unknown_kinds_are_rejected():
    assert set(corpus.noise("silence", 0.5, 0.0)) == {0}
    with pytest.raises(ValueError):
        corpus.noise("thunder", 1.0, 0.1)


def test_build_writes_a_corpus_the_evaluation_loader_accepts(tmp_path):
    calls = []

    def fake_tts(engine, voice, text):
        calls.append((engine, voice, text))
        return _tone(24000)

    path = corpus.build(tmp_path, fake_tts)
    loaded = manifest.load_manifest(path)
    manifest.require_coverage(loaded)
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["synthetic"] is True and all(c["consent"] is True for c in body["clips"])
    speech = [c for c in body["clips"] if c["category"] == "speech"]
    assert [c["reference"] for c in speech] == list(corpus.EN_SENTENCES + corpus.RU_SENTENCES)
    assert {e for e, _, _ in calls} == {"kokoro", "silero-v5-russian"}
    with wave.open(str(tmp_path / "en" / "001.wav"), "rb") as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16000, 1, 2)


def test_build_fails_cleanly_when_the_sidecar_returns_no_audio(tmp_path):
    with pytest.raises(corpus.CorpusError):
        corpus.build(tmp_path, lambda engine, voice, text: (b"", 16000))
