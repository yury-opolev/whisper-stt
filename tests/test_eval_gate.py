import json
import wave

import pytest

import config
import ct2_engine
from evaluation import gate, manifest, memory, runner


def _corpus(tmp_path, en=20, ru=20, non_speech=10):
    clips = []
    for language, count, category in (("en", en, "speech"), ("ru", ru, "speech"), ("en", non_speech, "non_speech")):
        for i in range(count):
            name = f"{category}{language}{i}.wav"
            with wave.open(str(tmp_path / name), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"\x01\x00" * (100 + len(clips)))
            reference = "" if category == "non_speech" else f"{language} word {i}"
            clips.append(
                {"file": name, "language": language, "reference": reference, "consent": True, "category": category}
            )
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"clips": clips}))
    return manifest.load_manifest(path)


class ScriptedEngine:
    device = "cuda"

    def __init__(self, corpus, hypotheses, backend="transformers", revision=None, decoding=None, tokens="ok"):
        self.by_len = {len(s.pcm()): h for s, h in zip(corpus.samples, hypotheses)}
        self.backend = backend
        self.model_revision = config.MODEL_REVISION if revision is None else revision
        self.decoding_settings = decoding
        self.tokens = tokens
        self.calls = []
        self.fail_on = None

    def _text(self, pcm, method, language, prompt):
        self.calls.append((method, language, prompt))
        if self.fail_on:
            raise RuntimeError(self.fail_on)
        return self.by_len[len(pcm)] or None

    def transcribe(self, pcm, language, prompt):
        return self._text(pcm, "plain", language, prompt)

    def transcribe_detailed(self, pcm, language, prompt):
        text = self._text(pcm, "detailed", language, prompt)
        if text is None:
            return None, []
        words = text.split()
        if self.tokens == "none":
            return text, []
        if self.tokens == "reversed":
            return text, [(w, 100 - i, 101 - i) for i, w in enumerate(words)]
        return text, [(w, i, i + 1) for i, w in enumerate(words)]


class Clock:
    def __init__(self, step):
        self.now, self.step, self.toggle = 0.0, step, False

    def __call__(self):
        self.toggle = not self.toggle
        if not self.toggle:
            self.now += self.step
        return self.now


def _exact(corpus):
    return [s.reference for s in corpus.samples]


def _sampler(peak=2000.0, scope="process"):
    return memory.PeakSampler(lambda: peak, scope, "test", interval=60)


def _run(corpus, hyps=None, step=0.1, sampler=None, paths=runner.PATHS, **engine_kw):
    engine = ScriptedEngine(corpus, hyps if hyps is not None else _exact(corpus), **engine_kw)
    result = runner.run_backend(engine, corpus, memory=sampler or _sampler(), clock=Clock(step), paths=paths)
    return result, engine


def _cand(corpus, hyps=None, **kw):
    kw.setdefault("backend", "ctranslate2")
    kw.setdefault("decoding", dict(ct2_engine.DECODING_SETTINGS))
    kw.setdefault("step", 0.05)
    return _run(corpus, hyps, **kw)[0]


def test_run_labels_and_measures_the_production_detailed_path_and_the_plain_path(tmp_path):
    corpus = _corpus(tmp_path)
    result, engine = _run(corpus, step=0.25)
    assert set(result["paths"]) == {"detailed", "plain"}
    for path in ("detailed", "plain"):
        en = result["paths"][path]["languages"]["en"]
        assert en["samples"] == 20 and en["wer"] == 0.0 and en["hallucinations"] == 0
        assert en["latencyP50Ms"] == pytest.approx(250.0) and en["latencyP95Ms"] == pytest.approx(250.0)
    assert {c[0] for c in engine.calls} == {"detailed", "plain"}
    assert {c[1:] for c in engine.calls} == {("auto", None)}


def test_run_can_be_limited_to_one_labeled_path(tmp_path):
    result, engine = _run(_corpus(tmp_path), paths=("plain",))
    assert set(result["paths"]) == {"plain"} and {c[0] for c in engine.calls} == {"plain"}


def test_run_scores_errors_and_hallucinations_on_speech_only(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[0] = "ok " * 20
    hyps[20] = "ru wrong 0"
    languages = _run(corpus, hyps)[0]["paths"]["detailed"]["languages"]
    assert languages["en"]["hallucinations"] == 1
    assert languages["ru"]["wordErrors"] == 1 and languages["ru"]["referenceWords"] == 60
    assert languages["en"]["samples"] == 20


def test_non_speech_output_is_a_hallucination_and_silence_is_not(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[40] = "thank you for watching"
    non_speech = _run(corpus, hyps)[0]["paths"]["detailed"]["nonSpeech"]
    assert non_speech == {"samples": 10, "hallucinations": 1}


def test_alignment_validity_is_measured_for_the_detailed_path(tmp_path):
    corpus = _corpus(tmp_path)
    good = _run(corpus)[0]["paths"]["detailed"]["languages"]["en"]
    bad_none = _run(corpus, tokens="none")[0]["paths"]["detailed"]["languages"]["en"]
    bad_order = _run(corpus, tokens="reversed")[0]["paths"]["detailed"]["languages"]["en"]
    assert good["alignedSamples"] == 20
    assert bad_none["alignedSamples"] == 0 and bad_order["alignedSamples"] == 0


def test_empty_engine_output_counts_as_full_error_not_a_crash(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = [""] * len(corpus.samples)
    assert _run(corpus, hyps)[0]["paths"]["detailed"]["languages"]["en"]["wer"] == 1.0


def test_run_records_backend_revision_decoding_and_memory_provenance(tmp_path):
    corpus = _corpus(tmp_path)
    result, _ = _run(corpus, backend="ctranslate2", decoding={"beam_size": 1})
    assert result["backend"] == "ctranslate2" and result["modelRevision"] == config.MODEL_REVISION
    assert result["decoding"] == {"beam_size": 1}
    assert result["memory"]["scope"] == "process" and result["memory"]["peakMb"] == 2000.0
    assert result["corpusFingerprint"] == corpus.fingerprint and result["device"] == "cuda"


def test_engine_failure_aborts_the_run_instead_of_inventing_numbers(tmp_path):
    corpus = _corpus(tmp_path)
    engine = ScriptedEngine(corpus, _exact(corpus))
    engine.fail_on = "boom"
    with pytest.raises(RuntimeError):
        runner.run_backend(engine, corpus, memory=_sampler(), clock=Clock(0.1))


def test_run_result_is_content_free(tmp_path):
    corpus = _corpus(tmp_path)
    blob = json.dumps(_run(corpus)[0], ensure_ascii=False)
    assert all(s.reference not in blob or not s.reference for s in corpus.samples if len(s.reference) > 6)
    assert str(tmp_path) not in blob and "word 1" not in blob


def _gate(tmp_path, base_hyps=None, cand_hyps=None, **cand_kw):
    corpus = _corpus(tmp_path)
    base = _run(corpus, base_hyps)[0]
    cand = _cand(corpus, cand_hyps, **cand_kw)
    return gate.evaluate_gate(base, cand, 20), base, cand, corpus


def test_gate_passes_only_with_pinned_transformers_baseline_ct2_candidate_and_real_measurements(tmp_path):
    result, *_ = _gate(tmp_path)
    assert result == {"passed": True, "reasons": []}


def test_gate_rejects_a_lowered_per_language_minimum(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    for minimum in (0, 1, 19):
        with pytest.raises(ValueError, match="floor"):
            gate.evaluate_gate(base, cand, minimum)


def test_gate_rejects_insufficient_coverage_in_either_run(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus)
    cand["paths"]["detailed"]["languages"]["ru"].update(samples=19, alignedSamples=19)
    assert "insufficient_coverage" in gate.evaluate_gate(_run(corpus)[0], cand, 20)["reasons"]
    base = _run(corpus)[0]
    base["paths"]["detailed"]["nonSpeech"]["samples"] = 9
    assert "insufficient_coverage" in gate.evaluate_gate(base, _cand(corpus), 20)["reasons"]

def test_gate_rejects_a_per_language_accuracy_regression_even_if_the_other_improves(tmp_path):
    corpus = _corpus(tmp_path)
    base_h, cand_h = _exact(corpus), _exact(corpus)
    base_h[0] = "en wrong"
    cand_h[20] = "ru wrong 0"
    result = gate.evaluate_gate(_run(corpus, base_h)[0], _cand(corpus, cand_h), 20)
    assert result["passed"] is False and result["reasons"] == ["accuracy_regression:ru"]


def test_gate_rejects_a_speech_hallucination_regression(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[0] += " " + " ".join(["thanks"] * 10)
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, hyps), 20)
    assert "hallucination_regression:en" in result["reasons"]


def test_gate_rejects_a_non_speech_hallucination_regression(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[45] = "thank you"
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, hyps), 20)
    assert result["reasons"] == ["non_speech_hallucination_regression"]


def test_gate_rejects_an_alignment_regression_on_the_detailed_path(tmp_path):
    corpus = _corpus(tmp_path)
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, tokens="none"), 20)
    assert "alignment_regression:en" in result["reasons"] and "alignment_regression:ru" in result["reasons"]


def test_gate_requires_the_production_detailed_path(tmp_path):
    corpus = _corpus(tmp_path)
    plain_only = _run(corpus, paths=("plain",))[0]
    cand = _cand(corpus, paths=("plain",))
    result = gate.evaluate_gate(plain_only, cand, 20)
    assert result["passed"] is False and "detailed_path_missing" in result["reasons"]


@pytest.mark.parametrize("scope", ["whole_gpu", "unknown"])
def test_whole_gpu_memory_cannot_support_promotion(tmp_path, scope):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, sampler=_sampler(scope=scope))
    result = gate.evaluate_gate(_run(corpus)[0], cand, 20)
    assert result["passed"] is False and "memory_not_per_process" in result["reasons"]


def test_unavailable_per_process_memory_fails_the_gate_without_any_fallback(tmp_path):
    corpus = _corpus(tmp_path)
    na = memory.PeakSampler(lambda: None, "process", "nvidia-smi", interval=60)
    result = gate.evaluate_gate(_run(corpus, sampler=na)[0], _cand(corpus), 20)
    assert result["passed"] is False and "memory_incomplete" in result["reasons"]


def test_gate_requires_positive_latency(tmp_path):
    corpus = _corpus(tmp_path)
    result = gate.evaluate_gate(_run(corpus, step=0.0)[0], _cand(corpus), 20)
    assert "latency_unmeasured" in result["reasons"]


def test_gate_requires_both_runs_on_cuda(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    cand["device"] = "cpu"
    assert "not_cuda" in gate.evaluate_gate(base, cand, 20)["reasons"]


def test_gate_rejects_runs_over_different_corpora(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    cand["corpusFingerprint"] = "0" * 64
    assert "corpus_mismatch" in gate.evaluate_gate(base, cand, 20)["reasons"]


def test_swapped_runs_cannot_promote(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    reasons = gate.evaluate_gate(cand, base, 20)["reasons"]
    assert "baseline_not_transformers" in reasons and "candidate_not_ctranslate2" in reasons


def test_a_run_compared_with_itself_cannot_promote(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    assert gate.evaluate_gate(base, base, 20)["passed"] is False
    assert gate.evaluate_gate(cand, cand, 20)["passed"] is False


def test_unpinned_or_missing_revision_cannot_promote(tmp_path):
    corpus = _corpus(tmp_path)
    for revision in ("main", ""):
        cand = _cand(corpus, revision=revision)
        assert "revision_unpinned" in gate.evaluate_gate(_run(corpus)[0], cand, 20)["reasons"]
    base = _run(corpus, revision="0" * 40)[0]
    assert "revision_unpinned" in gate.evaluate_gate(base, _cand(corpus), 20)["reasons"]


def test_candidate_must_record_the_explicit_greedy_decoding(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, decoding={"beam_size": 5})
    assert "decoding_mismatch" in gate.evaluate_gate(_run(corpus)[0], cand, 20)["reasons"]
    cand = _cand(corpus, decoding=None)
    assert "decoding_mismatch" in gate.evaluate_gate(_run(corpus)[0], cand, 20)["reasons"]


def test_missing_or_malformed_runs_fail_instead_of_raising(tmp_path):
    _, base, cand, _ = _gate(tmp_path)
    for broken in ({}, {"format": 2}, {**cand, "paths": None}, {k: v for k, v in cand.items() if k != "memory"}):
        result = gate.evaluate_gate(base, broken, 20)
        assert result["passed"] is False and "malformed_run" in result["reasons"]
        assert gate.evaluate_gate(broken, cand, 20)["passed"] is False


def test_report_records_the_effective_policy_and_is_content_free(tmp_path):
    result, base, cand, corpus = _gate(tmp_path)
    report = gate.build_report(base, cand, result, 20)
    assert report["policy"] == {
        "minPerLanguage": 20, "perLanguageFloor": 20, "minNonSpeech": 10, "requiredPath": "detailed",
        "minImprovement": 0.15, "latencyRegressionAllowed": False, "memoryRegressionAllowed": False,
        "improvementRequired": "all-language p50 and p95 latency, or peak memory, at least minImprovement better",
        "baselineBackend": "transformers", "candidateBackend": "ctranslate2",
        "pinnedRevision": config.MODEL_REVISION, "memoryScopeRequired": "process",
    }
    blob = json.dumps(report, ensure_ascii=False)
    assert report["promotionEvidence"] is True
    assert str(tmp_path) not in blob and "word 1" not in blob


def test_report_never_claims_promotion_when_the_gate_fails(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, sampler=_sampler(scope="whole_gpu"))
    base = _run(corpus)[0]
    report = gate.build_report(base, cand, gate.evaluate_gate(base, cand, 20), 20)
    assert report["promotionEvidence"] is False and "memory_not_per_process" in report["gate"]["reasons"]


def test_plain_final_pass_regressions_are_reported_separately_from_the_gate(tmp_path):
    corpus = _corpus(tmp_path)
    base, cand = _run(corpus)[0], _cand(corpus)
    cand["paths"]["plain"]["languages"]["en"].update(wer=0.5, wordErrors=30)
    report = gate.build_report(base, cand, gate.evaluate_gate(base, cand, 20), 20)
    assert report["plainFinalPass"] == {"measured": True, "regressions": ["accuracy_regression:en"]}
    assert report["gate"]["passed"] is True


def _stats(run, path="detailed"):
    return run["paths"][path]["languages"]


def test_candidate_slower_than_baseline_in_any_language_is_rejected(tmp_path):
    corpus = _corpus(tmp_path)
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, step=0.2), 20)
    assert result["passed"] is False
    assert "latency_regression:en" in result["reasons"] and "latency_regression:ru" in result["reasons"]


@pytest.mark.parametrize("field", ["latencyP50Ms", "latencyP95Ms"])
def test_a_tail_or_median_regression_in_one_language_is_rejected_despite_other_gains(tmp_path, field):
    corpus = _corpus(tmp_path)
    base = _run(corpus)[0]
    cand = _cand(corpus)
    _stats(cand)["ru"]["latencyP95Ms"] = _stats(base)["ru"]["latencyP95Ms"] * (1.01 if field == "latencyP95Ms" else 2)
    _stats(cand)["ru"]["latencyP50Ms"] = _stats(base)["ru"]["latencyP50Ms"] * (1.01 if field == "latencyP50Ms" else 0.5)
    result = gate.evaluate_gate(base, cand, 20)
    assert result["reasons"] == ["latency_regression:ru"]


def test_higher_peak_process_memory_is_rejected_even_when_much_faster(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, step=0.01, sampler=_sampler(peak=2500.0))
    result = gate.evaluate_gate(_run(corpus)[0], cand, 20)
    assert result["reasons"] == ["memory_regression"]


def test_equal_latency_and_memory_is_not_a_meaningful_improvement(tmp_path):
    corpus = _corpus(tmp_path)
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, step=0.1), 20)
    assert result["reasons"] == ["no_meaningful_improvement"]


def test_a_ten_percent_gain_is_below_the_improvement_threshold(tmp_path):
    corpus = _corpus(tmp_path)
    result = gate.evaluate_gate(_run(corpus)[0], _cand(corpus, step=0.09), 20)
    assert result["reasons"] == ["no_meaningful_improvement"]


def test_exactly_fifteen_percent_faster_everywhere_is_enough(tmp_path):
    corpus = _corpus(tmp_path)
    assert gate.evaluate_gate(_run(corpus)[0], _cand(corpus, step=0.085), 20)["passed"] is True


def test_fifteen_percent_less_peak_memory_alone_is_enough_when_latency_does_not_regress(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, step=0.1, sampler=_sampler(peak=1700.0))
    assert gate.evaluate_gate(_run(corpus)[0], cand, 20)["passed"] is True


def test_a_gain_in_only_one_language_is_not_a_latency_improvement(tmp_path):
    corpus = _corpus(tmp_path)
    base = _run(corpus)[0]
    cand = _cand(corpus, step=0.1)
    _stats(cand)["en"]["latencyP50Ms"] = _stats(base)["en"]["latencyP50Ms"] * 0.5
    _stats(cand)["en"]["latencyP95Ms"] = _stats(base)["en"]["latencyP95Ms"] * 0.5
    assert gate.evaluate_gate(base, cand, 20)["reasons"] == ["no_meaningful_improvement"]


def test_improvement_never_excuses_a_quality_regression(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[0] = "en wrong"
    cand = _cand(corpus, hyps, step=0.01, sampler=_sampler(peak=500.0))
    assert gate.evaluate_gate(_run(corpus)[0], cand, 20)["reasons"] == ["accuracy_regression:en"]


def _mutate(run, where, value):
    node = run
    for key in where[:-1]:
        node = node[key]
    node[where[-1]] = value


BAD_VALUES = [
    (("paths", "detailed", "languages", "en", "wer"), float("nan")),
    (("paths", "detailed", "languages", "en", "wer"), -0.1),
    (("paths", "detailed", "languages", "en", "wer"), float("inf")),
    (("paths", "detailed", "languages", "ru", "latencyP50Ms"), float("nan")),
    (("paths", "detailed", "languages", "ru", "latencyP95Ms"), float("inf")),
    (("paths", "detailed", "languages", "ru", "latencyP50Ms"), -1.0),
    (("paths", "detailed", "languages", "en", "samples"), -20),
    (("paths", "detailed", "languages", "en", "samples"), 20.5),
    (("paths", "detailed", "languages", "en", "samples"), True),
    (("paths", "detailed", "languages", "en", "hallucinations"), 21),
    (("paths", "detailed", "languages", "en", "hallucinations"), -1),
    (("paths", "detailed", "languages", "en", "alignedSamples"), 21),
    (("paths", "detailed", "languages", "en", "wordErrors"), -1),
    (("paths", "detailed", "languages", "en", "wordErrors"), 5),
    (("paths", "detailed", "nonSpeech", "hallucinations"), 11),
    (("paths", "detailed", "nonSpeech", "samples"), -10),
    (("paths", "plain", "languages", "en", "latencyP50Ms"), float("nan")),
    (("memory", "peakMb"), float("nan")),
    (("memory", "peakMb"), -5.0),
    (("memory", "peakMb"), float("inf")),
]


@pytest.mark.parametrize("where,value", BAD_VALUES)
@pytest.mark.parametrize("which", ["baseline", "candidate"])
def test_impossible_or_nonfinite_values_make_the_run_malformed(tmp_path, where, value, which):
    corpus = _corpus(tmp_path)
    base, cand = _run(corpus)[0], _cand(corpus)
    _mutate(base if which == "baseline" else cand, where, value)
    result = gate.evaluate_gate(base, cand, 20)
    assert result == {"passed": False, "reasons": ["malformed_run"]}
    report = gate.build_report(base, cand, result, 20)
    assert report["promotionEvidence"] is False


def test_run_records_the_language_actually_sent_and_the_gate_rejects_mixed_languages(tmp_path):
    corpus = _corpus(tmp_path)
    auto, _ = _run(corpus)
    assert auto["language"] == "auto"
    engine = ScriptedEngine(corpus, _exact(corpus))
    forced = runner.run_backend(engine, corpus, memory=_sampler(), clock=Clock(0.1), language="ru")
    assert forced["language"] == "ru" and {c[1] for c in engine.calls} == {"ru"}
    candidate = _cand(corpus)
    candidate["language"] = "ru"
    assert "language_mismatch" in gate.evaluate_gate(auto, candidate, 20)["reasons"]


def _unmeasured():
    return memory.PeakSampler(lambda: None, "process", "nvidia-smi", interval=60)


def test_memory_waiver_reports_unmeasured_memory_instead_of_failing(tmp_path):
    corpus = _corpus(tmp_path)
    base = _run(corpus, sampler=_unmeasured())[0]
    result = gate.evaluate_gate(base, _cand(corpus, sampler=_unmeasured()), 20, memory_unmeasured_ok=True)
    assert result == {"passed": True, "reasons": [], "waivers": ["memory_unmeasured_ok"],
                      "memoryEvidence": "unmeasured"}


def test_memory_waiver_lets_latency_carry_but_never_unmeasured_memory(tmp_path):
    corpus = _corpus(tmp_path)
    base = _run(corpus, sampler=_unmeasured())[0]
    cand = _cand(corpus, step=0.1, sampler=_unmeasured())
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True)
    assert result["reasons"] == ["no_meaningful_improvement"] and result["memoryEvidence"] == "unmeasured"


def test_memory_waiver_ignores_a_one_sided_measurement(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, step=0.1, sampler=_sampler(peak=1000.0))
    result = gate.evaluate_gate(_run(corpus, sampler=_unmeasured())[0], cand, 20, memory_unmeasured_ok=True)
    assert result["reasons"] == ["no_meaningful_improvement"] and result["memoryEvidence"] == "unmeasured"


def test_memory_waiver_keeps_measured_memory_fully_judged(tmp_path):
    corpus = _corpus(tmp_path)
    cand = _cand(corpus, step=0.01, sampler=_sampler(peak=2500.0))
    result = gate.evaluate_gate(_run(corpus)[0], cand, 20, memory_unmeasured_ok=True)
    assert result["reasons"] == ["memory_regression"] and result["memoryEvidence"] == "process"


def test_memory_waiver_never_hides_a_quality_regression(tmp_path):
    corpus = _corpus(tmp_path)
    hyps = _exact(corpus)
    hyps[0] = "en wrong 0"
    base = _run(corpus, sampler=_unmeasured())[0]
    cand = _cand(corpus, hyps, sampler=_unmeasured())
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True)
    assert result["passed"] is False and result["reasons"] == ["accuracy_regression:en"]


def test_report_records_the_memory_waiver_in_its_policy(tmp_path):
    corpus = _corpus(tmp_path)
    base, cand = _run(corpus, sampler=_unmeasured())[0], _cand(corpus, sampler=_unmeasured())
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True)
    report = gate.build_report(base, cand, result, 20, memory_unmeasured_ok=True)
    assert report["policy"]["memoryUnmeasuredOk"] is True
    assert report["gate"]["waivers"] == ["memory_unmeasured_ok"] and report["promotionEvidence"] is True
    assert "memoryUnmeasuredOk" not in gate.build_report(base, cand, result, 20)["policy"]

def _tol_run(backend, en, ru, non_speech, p50, p95):
    def lang(wer, latency_p50, latency_p95):
        return {"samples": 20000, "referenceWords": 20000, "wordErrors": round(wer * 20000), "wer": round(wer * 20000) / 20000,
                "hallucinations": 0, "alignedSamples": 20000, "latencyP50Ms": latency_p50, "latencyP95Ms": latency_p95}

    return {
        "format": runner.FORMAT, "backend": backend, "device": "cuda", "corpusFingerprint": "f",
        "modelRevision": config.MODEL_REVISION, "language": "auto",
        "decoding": dict(ct2_engine.DECODING_SETTINGS) if backend == "ctranslate2" else {},
        "memory": {"scope": "process", "complete": True, "peakMb": 2000.0, "samples": 3},
        "paths": {"detailed": {
            "nonSpeech": {"samples": 72, "hallucinations": non_speech},
            "languages": {"en": lang(en, *p50[0:1], p95[0]), "ru": lang(ru, p50[1], p95[1])},
        }},
    }


def _pair(cand_en=0.05344, cand_ru=0.04512, cand_ns=63, cand_p50=(1904, 1467), cand_p95=(3188, 2495)):
    base = _tol_run("transformers", 0.05175, 0.04149, 56, (3231, 4041), (4394, 6650))
    cand = _tol_run("ctranslate2", cand_en, cand_ru, cand_ns, cand_p50, cand_p95)
    return base, cand


def test_tolerance_is_off_by_default_and_real_data_fails_strict(tmp_path):
    base, cand = _pair()
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True)
    assert not result["passed"]
    assert set(result["reasons"]) == {
        "accuracy_regression:en", "accuracy_regression:ru", "non_speech_hallucination_regression"}
    assert "tolerated" not in result and result["waivers"] == [gate.MEMORY_WAIVER]


def test_tolerance_passes_real_data_and_lists_what_was_tolerated():
    base, cand = _pair()
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert result["passed"] and result["reasons"] == []
    assert result["tolerated"] == [
        "accuracy_regression:en", "accuracy_regression:ru", "non_speech_hallucination_regression"]
    assert result["waivers"] == [gate.MEMORY_WAIVER, "tolerance"]


def test_tolerance_without_any_regression_records_an_empty_tolerated_list():
    base, cand = _pair(cand_en=0.05, cand_ru=0.04, cand_ns=50)
    result = gate.evaluate_gate(base, cand, 20, tolerance=True, memory_unmeasured_ok=True)
    assert result["passed"] and result["tolerated"] == []


def test_wer_just_over_the_tolerance_fails():
    base, cand = _pair(cand_en=0.05175 + gate.TOLERANCE_WER_ABS + 0.0002)
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert not result["passed"] and "accuracy_regression:en" in result["reasons"]


def test_non_speech_over_ten_points_fails():
    base, cand = _pair(cand_ns=64)
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert result["reasons"] == ["non_speech_hallucination_regression"]


def test_tolerated_regression_needs_thirty_percent_p50_improvement():
    base, cand = _pair(cand_p50=(2423, 1467))
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert result["reasons"] == ["insufficient_improvement_for_tolerance"]


def test_tolerated_regression_still_needs_the_normal_p95_improvement():
    base, cand = _pair(cand_p95=(4394, 2495))
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert not result["passed"] and "no_meaningful_improvement" in result["reasons"]


def test_speech_hallucination_and_alignment_stay_strict_under_tolerance():
    base, cand = _pair()
    lang = cand["paths"]["detailed"]["languages"]["en"]
    lang["hallucinations"], lang["alignedSamples"] = 1, 19999
    result = gate.evaluate_gate(base, cand, 20, memory_unmeasured_ok=True, tolerance=True)
    assert {"hallucination_regression:en", "alignment_regression:en"} <= set(result["reasons"])


def test_report_policy_records_tolerance_only_when_on():
    base, cand = _pair()
    on = gate.build_report(base, cand, {"passed": True, "reasons": []}, 20, tolerance=True)
    off = gate.build_report(base, cand, {"passed": True, "reasons": []}, 20)
    assert on["policy"]["tolerance"] == {"werAbs": 0.005, "nonSpeechHallucinationAbs": 0.10, "minP50Improvement": 0.30}
    assert "tolerance" not in off["policy"]


def test_memory_regression_still_fails_when_a_regression_is_tolerated():
    base, cand = _pair()
    cand["memory"]["peakMb"] = 2500.0
    result = gate.evaluate_gate(base, cand, 20, tolerance=True)
    assert not result["passed"] and "memory_regression" in result["reasons"]


def test_memory_cannot_carry_a_tolerated_regression():
    base, cand = _pair(cand_p50=(2423, 1467), cand_p95=(4394, 6650 * 0.84))
    cand["memory"]["peakMb"] = 1000.0
    result = gate.evaluate_gate(base, cand, 20, tolerance=True)
    assert "insufficient_improvement_for_tolerance" in result["reasons"] and not result["passed"]
