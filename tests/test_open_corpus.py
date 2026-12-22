import array
import io
import json
import math
import shutil
import wave

import pytest

from evaluation import manifest
from scripts import build_open_corpus as corpus

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def _tsv(rows):
    return "".join(f"{i}\t{name}\t{raw}\tnormalized\tp h |\t{samples}\tMALE\n" for i, (name, raw, samples) in enumerate(rows))


def _rows(count):
    return [(f"{i}.wav", f'He said "no", twice: {i}.', 16000) for i in range(count)]


def _wav(rate, seconds=0.5, channels=1, hz=440.0):
    tone = array.array("h")
    for i in range(int(rate * seconds)):
        tone.extend([int(8000 * math.sin(2 * math.pi * hz * i / rate))] * channels)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(tone.tobytes())
    return buffer.getvalue()


def _rms(samples):
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def test_tsv_uses_the_raw_transcription_and_keeps_quotes():
    (row,) = corpus.parse_fleurs_tsv(_tsv([("a.wav", '"Quoted", Ёж said.', 32000)]) + "\n")
    assert row == corpus.Utterance("a.wav", '"Quoted", Ёж said.', 32000)


def test_tsv_with_an_unexpected_layout_is_rejected():
    with pytest.raises(corpus.CorpusError):
        corpus.parse_fleurs_tsv("id\tfile\ttext\n")


def test_selection_is_seeded_order_independent_and_skips_unusable_clips():
    rows = [corpus.Utterance(f"{i}.wav", "words", 16000) for i in range(50)]
    rows += [corpus.Utterance("long.wav", "words", 30 * 16000 + 1), corpus.Utterance("mute.wav", "...", 16000)]
    first = corpus.select_utterances(rows, 10, seed=1)
    assert first == corpus.select_utterances(list(reversed(rows)), 10, seed=1)
    assert first != corpus.select_utterances(rows, 10, seed=2)
    assert len({r.filename for r in first}) == 10
    everything = corpus.select_utterances(rows, 100, seed=1)
    assert {r.filename for r in everything} == {f"{i}.wav" for i in range(50)}


def test_noise_selection_excludes_human_and_animal_voices_and_spreads_classes():
    lines = ["filename,fold,target,category,esc10,src_file,take"]
    for category in ("laughing", "coughing", "breathing", "dog", "rain", "engine", "keyboard_typing"):
        lines += [f"{category}-{i}.wav,1,0,{category},False,1,A" for i in range(5)]
    chosen = corpus.select_noise("\n".join(lines) + "\n", 6, seed=3)
    assert sorted(category for _, category in chosen) == ["engine"] * 2 + ["keyboard_typing"] * 2 + ["rain"] * 2
    assert len({name for name, _ in chosen}) == 6
    with pytest.raises(corpus.CorpusError):
        corpus.select_noise("\n".join(lines), 16, seed=3)


@needs_ffmpeg
def test_decode_resamples_any_wav_to_16k_mono():
    samples = corpus.decode_pcm16(_wav(44100, 0.5, channels=2), "ffmpeg")
    assert len(samples) == pytest.approx(8000, abs=2)
    assert _rms(samples) == pytest.approx(8000 / math.sqrt(2), rel=0.05)


@needs_ffmpeg
def test_decode_rejects_data_that_is_not_audio():
    with pytest.raises(corpus.CorpusError):
        corpus.decode_pcm16(b"not audio", "ffmpeg")


@needs_ffmpeg
def test_opus_roundtrip_keeps_length_and_alignment_but_is_lossy():
    source = corpus.decode_pcm16(_wav(16000, 1.0), "ffmpeg")
    result = corpus.opus_roundtrip(source, "ffmpeg")
    assert len(result) == len(source) and result != source
    assert _rms(result) == pytest.approx(_rms(source), rel=0.1)
    difference = [a - b for a, b in zip(source[1600:-1600], result[1600:-1600])]
    assert _rms(difference) < 0.3 * _rms(source)


@pytest.mark.parametrize("amplitude", [30, 30000])
def test_speech_level_is_normalized_so_quiet_recordings_pass_the_silence_gate(amplitude):
    leveled = corpus.normalize_level(array.array("h", [amplitude, -amplitude] * 800))
    assert _rms(leveled) / 32768 == pytest.approx(corpus.SPEECH_RMS, rel=0.01)


def test_leveling_never_clips_and_leaves_digital_silence_alone():
    peaky = array.array("h", [10] * 999 + [1000])
    assert max(corpus.normalize_level(peaky)) == pytest.approx(0.97 * 32767, abs=1)
    silence = array.array("h", [0] * 100)
    assert corpus.normalize_level(silence) == silence


def _fake_sources(count=25):
    lines = ["filename,fold,target,category,esc10,src_file,take"]
    lines += [f"n{i}.wav,1,0,{('rain', 'engine', 'wind')[i % 3]},False,1,A" for i in range(45)]

    def fleurs(language, select):
        chosen = select(corpus.parse_fleurs_tsv(_tsv(_rows(count))))
        return [(row, b"speech") for row in chosen]

    return corpus.Sources(fleurs=fleurs, noise_index=lambda: "\n".join(lines), noise_audio=lambda name: b"noise")


def _fake_decode(data):
    return array.array("h", [100] * 160)


def _fake_roundtrip(samples):
    return array.array("h", [101] * len(samples))


def _build(folder, opus):
    codec = corpus.Codec(_fake_decode, _fake_roundtrip if opus else None)
    path = corpus.build(folder, _fake_sources(), codec, corpus.Options(per_language=22, noise_clips=30))
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_build_writes_an_attributed_corpus_the_loader_accepts(tmp_path):
    path, body = _build(tmp_path, opus=False)
    manifest.require_coverage(manifest.load_manifest(path))
    assert body["synthetic"] is False and body["opusRoundTrip"] is False
    assert all(c["consent"] is True and c["source"] and c["license"] for c in body["clips"])
    speech = [c for c in body["clips"] if c["category"] == "speech"]
    assert [sum(c["language"] == lang for c in speech) for lang in ("en", "ru")] == [22, 22]
    assert len(body["clips"]) - len(speech) == 30 + 12
    attribution = (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert "CC-BY-4.0" in attribution and "ESC-50" in attribution


@pytest.mark.parametrize("opus", [False, True])
def test_build_passes_every_clip_through_the_codec_only_when_asked(tmp_path, opus):
    _, body = _build(tmp_path, opus)
    assert body["opusRoundTrip"] is opus
    assert body["clips"][0]["reference"].startswith('He said "no"')
    with wave.open(str(tmp_path / body["clips"][0]["file"]), "rb") as clip:
        assert array.array("h", clip.readframes(1))[0] == (101 if opus else round(corpus.SPEECH_RMS * 32767))


def test_a_failed_build_leaves_no_reusable_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    def broken(data):
        raise corpus.CorpusError("decode failed")

    with pytest.raises(corpus.CorpusError):
        corpus.build(tmp_path, _fake_sources(), corpus.Codec(broken, None), corpus.Options(22, 30))
    assert not (tmp_path / "manifest.json").exists()
