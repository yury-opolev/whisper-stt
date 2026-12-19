"""Run ONE already-built engine over a corpus and return a content-free aggregate.

One backend per process: the caller builds a single engine, so two GPU models are
never resident together. Both production entry points are measured and labeled:
`detailed` (word-timed; what the Cortex streaming wrapper uses for partial passes and,
by default, the final pass) and `plain` (the opt-in plain final pass). Results hold only
counts, rates and timings.
"""
import time

from evaluation import metrics
from evaluation.manifest import LANGUAGES

FORMAT = 2
PATHS = ("detailed", "plain")
_BYTES_PER_MS = 32  # 16 kHz mono 16-bit
_ALIGNMENT_TOLERANCE_MS = 500


def _decode(engine, path: str, pcm: bytes, language: str) -> tuple:
    if path == "detailed":
        return engine.transcribe_detailed(pcm, language, None)
    return engine.transcribe(pcm, language, None), None


def _aligned(text, tokens, duration_ms: float) -> bool:
    """Non-empty, ordered, in-bounds word timing for a non-empty transcript."""
    if not text or not tokens:
        return False
    previous_start = 0
    for _, start, end in tokens:
        if start < previous_start or end < start or end > duration_ms + _ALIGNMENT_TOLERANCE_MS:
            return False
        previous_start = start
    return True


def _empty_language(path: str) -> dict:
    totals = {"samples": 0, "referenceWords": 0, "wordErrors": 0, "hallucinations": 0, "latencies": []}
    if path == "detailed":
        totals["alignedSamples"] = 0
    return totals


def _record_speech(totals: dict, sample, text, tokens, seconds: float) -> None:
    hypothesis = text or ""
    errors, ref_words = metrics.word_errors(sample.reference, hypothesis)
    totals["samples"] += 1
    totals["referenceWords"] += ref_words
    totals["wordErrors"] += errors
    totals["hallucinations"] += metrics.is_hallucination(sample.reference, hypothesis)
    totals["latencies"].append(seconds * 1000.0)
    if "alignedSamples" in totals:
        totals["alignedSamples"] += _aligned(text, tokens, len(sample.pcm()) / _BYTES_PER_MS)


def _summarize(totals: dict) -> dict:
    latencies = totals.pop("latencies")
    totals["wer"] = totals["wordErrors"] / totals["referenceWords"]
    totals["latencyP50Ms"] = metrics.percentile(latencies, 50)
    totals["latencyP95Ms"] = metrics.percentile(latencies, 95)
    return totals


def _measure_path(engine, corpus, path: str, clock, language: str) -> dict:
    # First sample once, untimed: CUDA/kernel warm-up is not latency.
    _decode(engine, path, corpus.samples[0].pcm(), language)
    languages = {language: _empty_language(path) for language in LANGUAGES}
    non_speech = {"samples": 0, "hallucinations": 0}
    for sample in corpus.samples:
        pcm = sample.pcm()
        start = clock()
        text, tokens = _decode(engine, path, pcm, language)
        seconds = clock() - start
        if sample.category == "non_speech":
            non_speech["samples"] += 1
            non_speech["hallucinations"] += bool(metrics.words(text or ""))
        else:
            _record_speech(languages[sample.language], sample, text, tokens, seconds)
    return {
        "languages": {k: _summarize(v) for k, v in languages.items() if v["samples"]},
        "nonSpeech": non_speech,
    }


def run_backend(engine, corpus, *, memory, clock=time.perf_counter, paths=PATHS, language="auto") -> dict:
    """The prompt is None and the language defaults to "auto" (the sidecar default, WHISPER_LANGUAGE).

    A deployment that configures a fixed language must evaluate with that same `language`;
    the language actually sent is recorded and the gate rejects mixed-language comparisons.

    `memory` is a started-on-entry peak sampler; the whole run executes inside it.
    """
    with memory:
        measured = {path: _measure_path(engine, corpus, path, clock, language) for path in paths}
    return {
        "format": FORMAT,
        "language": language,
        "backend": getattr(engine, "backend", "unknown"),
        "device": getattr(engine, "device", "unknown"),
        "modelRevision": getattr(engine, "model_revision", None),
        "decoding": getattr(engine, "decoding_settings", None),
        "corpusFingerprint": corpus.fingerprint,
        "memory": memory.result(),
        "paths": measured,
    }