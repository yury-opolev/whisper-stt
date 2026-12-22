"""Promotion gate: the ct2 candidate must not regress against the pinned Transformers baseline.

Everything is judged on the production `detailed` path; the plain final pass is reported
separately. Passing is necessary, not sufficient, evidence; reasons are codes, never content.

`memory_unmeasured_ok` is an explicit, recorded waiver for hosts where per-process GPU memory
cannot be read (Docker Desktop/WSL report N/A). With it, a run without usable per-process
memory is reported as "unmeasured" instead of failing, memory is then ignored entirely (it can
neither regress nor carry promotion) and the latency improvement alone must carry it.
"""
import math

import config
from ct2_engine import DECODING_SETTINGS
from evaluation.manifest import FLOOR_PER_LANGUAGE, LANGUAGES, MIN_NON_SPEECH
from evaluation.runner import FORMAT

REQUIRED_PATH = "detailed"
MIN_IMPROVEMENT = 0.15
_EPSILON = 1e-9
_LATENCY_KEYS = ("latencyP50Ms", "latencyP95Ms")
MEMORY_WAIVER = "memory_unmeasured_ok"
TOLERANCE_WAIVER = "tolerance"
TOLERANCE_WER_ABS = 0.005
TOLERANCE_NON_SPEECH_ABS = 0.10
TOLERANCE_MIN_P50_IMPROVEMENT = 0.30


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _measure(value) -> bool:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    return ok and math.isfinite(value) and value >= 0


def _language_valid(stats: dict) -> bool:
    counts = ("samples", "referenceWords", "wordErrors", "hallucinations")
    if not all(_count(stats[k]) for k in counts) or stats["samples"] < 1 or stats["referenceWords"] < 1:
        return False
    aligned = stats.get("alignedSamples", 0)
    if not _count(aligned) or max(stats["hallucinations"], aligned) > stats["samples"]:
        return False
    if not all(_measure(stats[k]) for k in ("wer", "latencyP50Ms", "latencyP95Ms")):
        return False
    return abs(stats["wer"] - stats["wordErrors"] / stats["referenceWords"]) < _EPSILON and (
        stats["latencyP50Ms"] <= stats["latencyP95Ms"]
    )


def _path_valid(path: dict) -> bool:
    quiet = path["nonSpeech"]
    if not (_count(quiet["samples"]) and _count(quiet["hallucinations"])):
        return False
    return quiet["hallucinations"] <= quiet["samples"] and all(
        _language_valid(stats) for stats in path["languages"].values()
    )


def _memory_valid(memory: dict) -> bool:
    peak = memory.get("peakMb")
    return (peak is None or _measure(peak)) and _count(memory.get("samples", 0))


def _well_formed(run) -> bool:
    try:
        return (
            run["format"] == FORMAT
            and isinstance(run["memory"], dict)
            and isinstance(run["paths"], dict)
            and all(k in run for k in ("backend", "device", "corpusFingerprint", "modelRevision", "decoding"))
            and _memory_valid(run["memory"])
            and all(_path_valid(path) for path in run["paths"].values())
        )
    except (KeyError, TypeError, AttributeError, ZeroDivisionError):
        return False


def _coverage_ok(path: dict, minimum: int) -> bool:
    languages = path["languages"]
    return (
        all(languages.get(language, {}).get("samples", 0) >= minimum for language in LANGUAGES)
        and path["nonSpeech"]["samples"] >= MIN_NON_SPEECH
    )


def _latency_ok(path: dict) -> bool:
    return all(
        stats.get("latencyP50Ms", 0) > 0 and stats.get("latencyP95Ms", 0) > 0
        for stats in path["languages"].values()
    )


def _memory_problem(memory: dict) -> list[str]:
    if memory.get("scope") != "process":
        return ["memory_not_per_process"]
    if not memory.get("complete") or not (memory.get("peakMb") or 0) > 0:
        return ["memory_incomplete"]
    return []


def _memory_usable(baseline: dict, candidate: dict, waived: bool) -> bool:
    """Without the waiver memory is always judged; with it only when both runs measured it."""
    return not waived or not (_memory_problem(baseline["memory"]) or _memory_problem(candidate["memory"]))


def _run_problems(run: dict, minimum: int, waived: bool) -> list[str]:
    path = run["paths"].get(REQUIRED_PATH)
    if path is None:
        return ["detailed_path_missing"]
    problems = []
    if not _coverage_ok(path, minimum):
        problems.append("insufficient_coverage")
    if run["device"] != "cuda":
        problems.append("not_cuda")
    if not _latency_ok(path):
        problems.append("latency_unmeasured")
    return problems + ([] if waived else _memory_problem(run["memory"]))


def _identity_problems(baseline: dict, candidate: dict) -> list[str]:
    problems = []
    if baseline["backend"] != "transformers":
        problems.append("baseline_not_transformers")
    if candidate["backend"] != "ctranslate2":
        problems.append("candidate_not_ctranslate2")
    if baseline["modelRevision"] != config.MODEL_REVISION or candidate["modelRevision"] != config.MODEL_REVISION:
        problems.append("revision_unpinned")
    if candidate["decoding"] != DECODING_SETTINGS:
        problems.append("decoding_mismatch")
    if baseline["corpusFingerprint"] != candidate["corpusFingerprint"]:
        problems.append("corpus_mismatch")
    if baseline.get("language") != candidate.get("language"):
        problems.append("language_mismatch")
    return problems


def _rate(stats: dict, key: str) -> float:
    return stats[key] / stats["samples"]


def _split(worse: float, allowed: float, code: str, reasons: list, tolerated: list | None) -> None:
    """A regression fails unless a tolerance is active and it stays within `allowed`."""
    if worse <= 0:
        return
    if tolerated is not None and worse <= allowed + _EPSILON:
        tolerated.append(code)
    else:
        reasons.append(code)


def _language_regressions(base: dict, cand: dict, tolerated: list | None = None) -> list[str]:
    reasons = []
    for language in LANGUAGES:
        b, c = base["languages"].get(language), cand["languages"].get(language)
        if not b or not c:
            continue
        _split(c["wer"] - b["wer"], TOLERANCE_WER_ABS, f"accuracy_regression:{language}", reasons, tolerated)
        if _rate(c, "hallucinations") > _rate(b, "hallucinations"):
            reasons.append(f"hallucination_regression:{language}")
        if "alignedSamples" in b and _rate(c, "alignedSamples") < _rate(b, "alignedSamples"):
            reasons.append(f"alignment_regression:{language}")
    return reasons


def _regressions(base: dict, cand: dict, tolerated: list | None = None) -> list[str]:
    reasons = _language_regressions(base, cand, tolerated)
    worse = _rate(cand["nonSpeech"], "hallucinations") - _rate(base["nonSpeech"], "hallucinations")
    _split(worse, TOLERANCE_NON_SPEECH_ABS, "non_speech_hallucination_regression", reasons, tolerated)
    return reasons


def _latency_regressions(base: dict, cand: dict) -> list[str]:
    return [
        f"latency_regression:{language}"
        for language in LANGUAGES
        if language in base["languages"]
        and language in cand["languages"]
        and any(cand["languages"][language][k] > base["languages"][language][k] for k in _LATENCY_KEYS)
    ]


def _better(candidate: float, baseline: float, improvement: float = MIN_IMPROVEMENT) -> bool:
    return candidate <= baseline * (1 - improvement) + _EPSILON


def _latency_improved(base: dict, cand: dict) -> bool:
    return all(
        _better(cand["languages"][language][k], base["languages"][language][k])
        for language in LANGUAGES
        for k in _LATENCY_KEYS
    )


def _p50_carries_tolerance(base: dict, cand: dict) -> bool:
    return all(
        _better(cand["languages"][language]["latencyP50Ms"], base["languages"][language]["latencyP50Ms"],
                TOLERANCE_MIN_P50_IMPROVEMENT)
        for language in LANGUAGES
    )


def _speed_memory_reasons(
    baseline: dict, candidate: dict, other_reasons: list[str], memory_usable: bool,
    memory_can_improve: bool = True,
) -> list[str]:
    """Candidate must not be slower or larger, and must be meaningfully better in one of them."""
    base, cand = baseline["paths"][REQUIRED_PATH], candidate["paths"][REQUIRED_PATH]
    base_peak, cand_peak = baseline["memory"]["peakMb"], candidate["memory"]["peakMb"]
    reasons = _latency_regressions(base, cand)
    if memory_usable and base_peak and cand_peak and cand_peak > base_peak:
        reasons.append("memory_regression")
    if other_reasons or reasons:
        return reasons
    memory_better = memory_usable and memory_can_improve and _better(cand_peak, base_peak)
    if not (_latency_improved(base, cand) or memory_better):
        reasons.append("no_meaningful_improvement")
    return reasons


def _dedupe(reasons: list[str]) -> list[str]:
    return list(dict.fromkeys(reasons))


def _evaluate(baseline: dict, candidate: dict, minimum: int, waived: bool, tolerated: list | None = None) -> list[str]:
    reasons = _identity_problems(baseline, candidate)
    for run in (baseline, candidate):
        reasons += _run_problems(run, minimum, waived)
    base_path = baseline["paths"].get(REQUIRED_PATH)
    cand_path = candidate["paths"].get(REQUIRED_PATH)
    if base_path and cand_path:
        reasons += _regressions(base_path, cand_path, tolerated)
        usable = _memory_usable(baseline, candidate, waived)
        # Tolerated regressions must be carried by latency; memory still cannot regress.
        reasons += _speed_memory_reasons(baseline, candidate, reasons, usable, not tolerated)
        if tolerated and not _p50_carries_tolerance(base_path, cand_path):
            reasons.append("insufficient_improvement_for_tolerance")
    return _dedupe(reasons)


def _waiver(baseline: dict, candidate: dict) -> dict:
    usable = _memory_usable(baseline, candidate, True)
    return {"waivers": [MEMORY_WAIVER], "memoryEvidence": "process" if usable else "unmeasured"}


def _extras(baseline: dict, candidate: dict, memory_unmeasured_ok: bool, tolerated: list | None) -> dict:
    extra = _waiver(baseline, candidate) if memory_unmeasured_ok else {}
    if tolerated is not None:
        extra["waivers"] = extra.get("waivers", []) + [TOLERANCE_WAIVER]
        extra["tolerated"] = _dedupe(tolerated)
    return extra


def evaluate_gate(
    baseline: dict, candidate: dict, min_per_language: int, memory_unmeasured_ok: bool = False,
    tolerance: bool = False,
) -> dict:
    if min_per_language < FLOOR_PER_LANGUAGE:
        raise ValueError(f"per-language minimum cannot be below the floor of {FLOOR_PER_LANGUAGE}")
    if not (_well_formed(baseline) and _well_formed(candidate)):
        return {"passed": False, "reasons": ["malformed_run"]}
    tolerated = [] if tolerance else None
    try:
        reasons = _evaluate(baseline, candidate, min_per_language, memory_unmeasured_ok, tolerated)
        extra = _extras(baseline, candidate, memory_unmeasured_ok, tolerated)
    except (KeyError, TypeError, ZeroDivisionError, AttributeError):
        reasons, extra = ["malformed_run"], {}
    return {"passed": not reasons, "reasons": reasons, **extra}


def _plain_report(baseline: dict, candidate: dict) -> dict:
    base, cand = baseline["paths"].get("plain"), candidate["paths"].get("plain")
    if not base or not cand:
        return {"measured": False, "regressions": []}
    return {"measured": True, "regressions": _language_regressions(base, cand)}


def _policy(min_per_language: int, memory_unmeasured_ok: bool, tolerance: bool = False) -> dict:
    policy = {
        "minPerLanguage": min_per_language,
        "perLanguageFloor": FLOOR_PER_LANGUAGE,
        "minNonSpeech": MIN_NON_SPEECH,
        "requiredPath": REQUIRED_PATH,
        "baselineBackend": "transformers",
        "candidateBackend": "ctranslate2",
        "pinnedRevision": config.MODEL_REVISION,
        "memoryScopeRequired": "process",
        "minImprovement": MIN_IMPROVEMENT,
        "latencyRegressionAllowed": False,
        "memoryRegressionAllowed": False,
        "improvementRequired": "all-language p50 and p95 latency, or peak memory, at least minImprovement better",
    }
    if memory_unmeasured_ok:
        policy["memoryUnmeasuredOk"] = True
        policy["improvementRequired"] += "; peak memory counts only when both runs measured it per process"
    if tolerance:
        policy["tolerance"] = {
            "werAbs": TOLERANCE_WER_ABS,
            "nonSpeechHallucinationAbs": TOLERANCE_NON_SPEECH_ABS,
            "minP50Improvement": TOLERANCE_MIN_P50_IMPROVEMENT,
        }
    return policy


def build_report(baseline: dict, candidate: dict, result: dict, min_per_language: int,
                 memory_unmeasured_ok: bool = False, tolerance: bool = False) -> dict:
    malformed = result["reasons"] == ["malformed_run"]
    plain = None if malformed else _plain_report(baseline, candidate)
    return {
        "format": 2,
        "policy": _policy(min_per_language, memory_unmeasured_ok, tolerance),
        "baseline": None if malformed else baseline,
        "candidate": None if malformed else candidate,
        "gate": result,
        "plainFinalPass": plain,
        "promotionEvidence": result["passed"],
    }
