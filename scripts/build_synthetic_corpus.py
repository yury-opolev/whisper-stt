"""Build a SYNTHETIC speech-to-text evaluation corpus from the local uni-voices TTS sidecar.

    python scripts/build_synthetic_corpus.py --out "%LOCALAPPDATA%/Cortex/stt-eval-corpus"

Writes 16 kHz mono 16-bit WAVs plus `manifest.json` for `python -m evaluation`:
English clips from Kokoro voices, Russian clips from Silero voices, and non-speech clips
(silence, low/pink/brown noise, mains hum, clicks) generated here. References are the exact
script sentences that were synthesized, so they are true by construction. The corpus is
synthetic TTS speech, not recorded human speech: it is evidence about the backends on clean
read speech and must be labelled as such wherever its results are quoted. Nothing is
uploaded; the only network call is to the TTS sidecar on the given (loopback) URL.
"""
import argparse
import array
import json
import math
import random
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

RATE = 16000
EN_VOICES = ("af_heart", "am_adam", "bf_emma", "am_michael", "af_bella", "bm_george")
RU_VOICES = ("kseniya", "aidar", "baya", "eugene", "xenia")
ENGINES = {"en": "kokoro", "ru": "silero-v5-russian"}
LEAD_SILENCE_S, TAIL_SILENCE_S = 0.25, 0.4
EN_SENTENCES = (
    "Log three sets of ten push ups for today.",
    "Start a ninety second rest timer, please.",
    "How many squats did I do on Monday?",
    "Remind me to drink some water in twenty minutes.",
    "I just finished my second set of pull ups.",
    "What's on my calendar for tomorrow morning?",
    "Add sixty kilos on the bench press, eight reps.",
    "Can you stop the timer, I'm ready to go again.",
    "Set an alarm for half past six tomorrow.",
    "How long was my run yesterday evening?",
    "Put milk, eggs and bread on the shopping list.",
    "I'm going to take a short break now.",
    "What was my best deadlift this month?",
    "Tell me a quick joke before my next set.",
    "Change the rest timer to two minutes.",
    "Did I already log my lunch today?",
    "I walked about four thousand steps this morning.",
    "Let's continue the workout with lunges.",
    "Remind me to call my mother at seven tonight.",
    "How much protein have I eaten so far?",
    "Skip the plank today, my back is sore.",
    "Thanks, that was really helpful.",
    "Read me the weather forecast for the weekend.",
    "Mark the last set as done and start the next one.",
)
RU_SENTENCES = (
    "Запиши три подхода по десять отжиманий.",
    "Поставь таймер отдыха на девяносто секунд.",
    "Сколько приседаний я сделал в понедельник?",
    "Напомни мне выпить воды через двадцать минут.",
    "Я только что закончил второй подход подтягиваний.",
    "Что у меня в календаре на завтрашнее утро?",
    "Добавь шестьдесят килограммов на жим лёжа, восемь повторений.",
    "Останови таймер, я готов продолжать.",
    "Поставь будильник на половину седьмого.",
    "Сколько времени длилась моя вчерашняя пробежка?",
    "Добавь молоко, яйца и хлеб в список покупок.",
    "Я сейчас сделаю небольшой перерыв.",
    "Какой у меня лучший результат в становой тяге за месяц?",
    "Расскажи короткую шутку перед следующим подходом.",
    "Измени таймер отдыха на две минуты.",
    "Я уже записал свой обед сегодня?",
    "Сегодня утром я прошёл около четырёх тысяч шагов.",
    "Давай продолжим тренировку выпадами.",
    "Напомни мне позвонить маме в семь вечера.",
    "Сколько белка я уже съел сегодня?",
    "Пропусти планку сегодня, у меня болит спина.",
    "Спасибо, это очень помогло.",
    "Расскажи прогноз погоды на выходные.",
    "Отметь последний подход и начни следующий.",
)
NOISE_CLIPS = (
    ("silence", 2.0, 0.0), ("silence", 1.0, 0.0), ("white", 2.0, 0.002), ("white", 2.0, 0.01),
    ("pink", 2.0, 0.01), ("pink", 3.0, 0.03), ("brown", 2.0, 0.01), ("brown", 3.0, 0.03),
    ("hum50", 2.0, 0.02), ("hum60", 2.0, 0.02), ("clicks", 2.0, 0.05), ("clicks", 3.0, 0.15),
)


class CorpusError(RuntimeError):
    """The sidecar did not produce usable audio."""


def _clamp(value: float) -> int:
    return max(-32768, min(32767, int(round(value * 32767))))


def to_pcm16(samples) -> array.array:
    return array.array("h", (_clamp(s) for s in samples))


def resample_pcm16(samples: array.array, src_rate: int, dst_rate: int) -> array.array:
    """Linear-interpolation resample of 16-bit mono PCM."""
    if src_rate == dst_rate or not samples:
        return array.array("h", samples)
    length = max(1, int(len(samples) * dst_rate / src_rate))
    step, last = src_rate / dst_rate, len(samples) - 1
    out = array.array("h")
    for i in range(length):
        pos = i * step
        left = min(int(pos), last)
        right = min(left + 1, last)
        frac = pos - left
        out.append(int(round(samples[left] * (1 - frac) + samples[right] * frac)))
    return out


def _scaled(raw: list, rms: float) -> list:
    current = math.sqrt(sum(v * v for v in raw) / len(raw)) or 1.0
    return [v * rms / current for v in raw]


def _pink(rng: random.Random, count: int) -> list:
    b0 = b1 = b2 = 0.0
    out = []
    for _ in range(count):
        white = rng.uniform(-1, 1)
        b0 = 0.99765 * b0 + white * 0.0990460
        b1 = 0.96300 * b1 + white * 0.2965164
        b2 = 0.57000 * b2 + white * 1.0526913
        out.append(b0 + b1 + b2 + white * 0.1848)
    return out


def _brown(rng: random.Random, count: int) -> list:
    level, out = 0.0, []
    for _ in range(count):
        level = 0.995 * level + rng.uniform(-1, 1) * 0.1
        out.append(level)
    return out


def _hum(base_hz: float, count: int) -> list:
    return [sum(math.sin(2 * math.pi * base_hz * k * i / RATE) / k for k in (1, 2, 3)) for i in range(count)]


def _clicks(rng: random.Random, count: int) -> list:
    out = [0.0] * count
    for _ in range(max(1, count // 4000)):
        start = rng.randrange(0, max(1, count - 40))
        for j in range(40):
            out[start + j] = math.exp(-j / 6) * rng.choice((-1, 1))
    return out


def noise(kind: str, seconds: float, rms: float, seed: int = 0) -> array.array:
    """Deterministic non-speech clip of `kind`, scaled to `rms` (0 = digital silence)."""
    count, rng = int(seconds * RATE), random.Random(seed)
    makers = {
        "white": lambda: [rng.uniform(-1, 1) for _ in range(count)],
        "pink": lambda: _pink(rng, count),
        "brown": lambda: _brown(rng, count),
        "hum50": lambda: _hum(50.0, count),
        "hum60": lambda: _hum(60.0, count),
        "clicks": lambda: _clicks(rng, count),
    }
    if kind == "silence" or rms == 0:
        return array.array("h", bytes(2 * count))
    if kind not in makers:
        raise ValueError(f"unknown noise kind {kind!r}")
    return to_pcm16(_scaled(makers[kind](), rms))


def write_wav(path: Path, samples: array.array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array.array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(data.tobytes())


def http_synthesize(base_url: str, engine: str, voice: str, text: str) -> tuple:
    """POST /v1/synthesize/stream; returns (pcm16 little-endian bytes, sample rate)."""
    body = json.dumps({"engine": engine, "voice": voice, "text": text, "sampleRate": RATE}).encode("utf-8")
    request = urllib.request.Request(f"{base_url.rstrip('/')}/v1/synthesize/stream", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read(), int(response.headers.get("X-Sample-Rate", RATE))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise CorpusError(f"TTS sidecar request failed for {engine}/{voice}: {exc}") from exc


def _speech_clip(synthesize, language: str, voice: str, text: str) -> array.array:
    pcm, rate = synthesize(ENGINES[language], voice, text)
    if len(pcm) < 2:
        raise CorpusError(f"no audio for a {language} sentence ({ENGINES[language]}/{voice})")
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder != "little":
        samples.byteswap()
    padded = noise("silence", LEAD_SILENCE_S, 0) + resample_pcm16(samples, rate, RATE)
    return padded + noise("silence", TAIL_SILENCE_S, 0)


def _speech_entries(out_dir: Path, synthesize) -> list:
    clips = []
    for language, sentences, voices in (("en", EN_SENTENCES, EN_VOICES), ("ru", RU_SENTENCES, RU_VOICES)):
        for index, text in enumerate(sentences, start=1):
            voice = voices[(index - 1) % len(voices)]
            name = f"{language}/{index:03d}.wav"
            write_wav(out_dir / name, _speech_clip(synthesize, language, voice, text))
            clips.append({"file": name, "language": language, "reference": text, "consent": True,
                          "category": "speech", "voice": voice})
    return clips


def _noise_entries(out_dir: Path) -> list:
    clips = []
    for index, (kind, seconds, rms) in enumerate(NOISE_CLIPS, start=1):
        name = f"noise/{index:02d}-{kind}.wav"
        write_wav(out_dir / name, noise(kind, seconds, rms, seed=index))
        clips.append({"file": name, "reference": "", "consent": True, "category": "non_speech"})
    return clips


def write_manifest(out_dir: Path, clips: list) -> Path:
    path = out_dir / "manifest.json"
    manifest = {
        "synthetic": True,
        "source": "uni-voices TTS (Kokoro en, Silero ru) + generated noise; references are the script text",
        "clips": clips,
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def build(out_dir: Path, synthesize) -> Path:
    """Write every clip and the manifest; `synthesize(engine, voice, text) -> (pcm, rate)`."""
    out_dir = Path(out_dir)
    clips = _speech_entries(out_dir, synthesize) + _noise_entries(out_dir)
    return write_manifest(out_dir, clips)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="corpus folder (keep it outside git)")
    parser.add_argument("--tts-url", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    try:
        path = build(Path(args.out), lambda e, v, t: http_synthesize(args.tts_url, e, v, t))
    except CorpusError as exc:
        print(f"corpus build failed: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
