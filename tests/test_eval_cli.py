import json
import wave

import config
import ct2_engine
from evaluation import cli, manifest, memory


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
            reference = "" if category == "non_speech" else f"{language} {i}"
            clips.append({"file": name, "language": language, "reference": reference, "consent": True,
                          "category": category})
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"clips": clips}))
    return str(path)


class FakeEngine:
    device = "cuda"

    def __init__(self, manifest_path, backend, wer_text=None):
        corpus = manifest.load_manifest(manifest_path)
        self.by_len = {len(s.pcm()): s.reference for s in corpus.samples}
        self.backend = backend
        self.model_revision = config.MODEL_REVISION
        self.decoding_settings = dict(ct2_engine.DECODING_SETTINGS) if backend == "ctranslate2" else None
        self.wer_text = wer_text

    def transcribe(self, pcm, language, prompt):
        text = self.by_len[len(pcm)]
        return (self.wer_text or text) or None

    def transcribe_detailed(self, pcm, language, prompt):
        text = self.transcribe(pcm, language, prompt)
        words = (text or "").split()
        return (text, [(w, i, i + 1) for i, w in enumerate(words)]) if text else (None, [])


def _sampler(_pid):
    return memory.PeakSampler(lambda: 1500.0, "process", "test", interval=60)


def _faster(path, factor=0.5):
    run = json.loads(open(path, encoding="utf-8").read())
    for stats in run["paths"]["detailed"]["languages"].values():
        stats["latencyP50Ms"] = max(stats["latencyP50Ms"] * factor, 1e-6)
        stats["latencyP95Ms"] = max(stats["latencyP95Ms"] * factor, 1e-6)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(run, handle)
    return path


def _never_build():
    raise AssertionError("engine must not be built for an unusable corpus")


class _Clock:
    """Deterministic clock: every timed decode takes exactly `step` seconds."""

    def __init__(self, step):
        self.step, self.now = step, 0.0

    def __call__(self):
        self.now += self.step / 2
        return self.now


def _run(tmp_path, name, backend, step=0.1, **kw):
    path = _corpus(tmp_path) if not (tmp_path / "m.json").exists() else str(tmp_path / "m.json")
    out = tmp_path / f"{name}.json"
    code = cli.main(["run", "--manifest", path, "--out", str(out)],
                    build_engine=lambda: FakeEngine(path, backend, **kw), memory_factory=_sampler,
                    clock=_Clock(step))
    assert code == 0
    return str(out)


def test_validate_rejects_english_only_corpus(tmp_path, capsys):
    code = cli.main(["validate", "--manifest", _corpus(tmp_path, 25, 0)])
    assert code == 2
    assert "insufficient ru coverage" in capsys.readouterr().err


def test_validate_accepts_sufficient_corpus_and_prints_only_counts(tmp_path, capsys):
    assert cli.main(["validate", "--manifest", _corpus(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert '"en": 20' in out and '"non_speech": 10' in out and str(tmp_path) not in out


def test_lowering_the_minimum_below_the_floor_is_rejected_everywhere(tmp_path, capsys):
    path = _corpus(tmp_path, 3, 3, 10)
    out = tmp_path / "r.json"
    for argv in (["validate", "--manifest", path, "--min-per-language", "0"],
                 ["run", "--manifest", path, "--out", str(out), "--min-per-language", "1"]):
        assert cli.main(argv, build_engine=_never_build) == 2
    assert "floor" in capsys.readouterr().err and not out.exists()


def test_run_refuses_an_insufficient_corpus_before_building_any_engine(tmp_path):
    out = tmp_path / "run.json"
    code = cli.main(["run", "--manifest", _corpus(tmp_path, 3, 0), "--out", str(out)], build_engine=_never_build)
    assert code == 2 and not out.exists()


def test_compare_with_floor_bypass_is_rejected(tmp_path):
    base, cand = _run(tmp_path, "b", "transformers"), _run(tmp_path, "c", "ctranslate2")
    code = cli.main(["compare", "--baseline", base, "--candidate", cand, "--report",
                     str(tmp_path / "r.json"), "--min-per-language", "0"])
    assert code == 2 and not (tmp_path / "r.json").exists()


def test_compare_passes_for_a_pinned_transformers_baseline_and_ct2_candidate(tmp_path):
    base, cand = _run(tmp_path, "b", "transformers"), _faster(_run(tmp_path, "c", "ctranslate2"))
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", cand, "--report", str(report)]) == 0
    body = json.loads(report.read_text())
    assert body["promotionEvidence"] is True and body["policy"]["minPerLanguage"] == 20


def test_compare_fails_on_regression_but_still_writes_an_honest_report(tmp_path):
    base = _run(tmp_path, "b", "transformers")
    cand = _run(tmp_path, "c", "ctranslate2", wer_text="completely different words")
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", cand, "--report", str(report)]) == 1
    body = json.loads(report.read_text())
    assert body["promotionEvidence"] is False and "accuracy_regression:en" in body["gate"]["reasons"]


def test_swapped_and_self_comparisons_never_produce_promotion_evidence(tmp_path):
    base, cand = _run(tmp_path, "b", "transformers"), _faster(_run(tmp_path, "c", "ctranslate2"))
    for first, second in ((cand, base), (base, base), (cand, cand)):
        report = tmp_path / "r.json"
        assert cli.main(["compare", "--baseline", first, "--candidate", second, "--report", str(report)]) == 1
        assert json.loads(report.read_text())["promotionEvidence"] is False


def test_missing_run_file_is_a_clean_failure_not_a_crash(tmp_path):
    base = _run(tmp_path, "b", "transformers")
    code = cli.main(["compare", "--baseline", base, "--candidate", str(tmp_path / "nope.json"),
                     "--report", str(tmp_path / "r.json")])
    assert code == 2 and not (tmp_path / "r.json").exists()


def test_whole_gpu_memory_from_the_cli_cannot_promote(tmp_path):
    path = _corpus(tmp_path)
    base = _run(tmp_path, "b", "transformers")
    out = tmp_path / "c.json"
    cli.main(["run", "--manifest", path, "--out", str(out)],
             build_engine=lambda: FakeEngine(path, "ctranslate2"),
             memory_factory=lambda pid: memory.PeakSampler(lambda: 9.0, "whole_gpu", "nvidia-smi", interval=60))
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", str(out), "--report", str(report)]) == 1
    assert "memory_not_per_process" in json.loads(report.read_text())["gate"]["reasons"]

def test_candidate_without_a_measured_improvement_cannot_promote(tmp_path):
    base, cand = _run(tmp_path, "b", "transformers"), _run(tmp_path, "c", "ctranslate2")
    base_run = json.loads(open(base, encoding="utf-8").read())
    for stats in base_run["paths"]["detailed"]["languages"].values():
        stats["latencyP50Ms"] = stats["latencyP95Ms"] = 1.0
    cand_run = json.loads(open(cand, encoding="utf-8").read())
    for stats in cand_run["paths"]["detailed"]["languages"].values():
        stats["latencyP50Ms"] = stats["latencyP95Ms"] = 1.0
    cand_run["memory"]["peakMb"] = base_run["memory"]["peakMb"] = 1500.0
    for path, run in ((base, base_run), (cand, cand_run)):
        open(path, "w", encoding="utf-8").write(json.dumps(run))
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", cand, "--report", str(report)]) == 1
    body = json.loads(report.read_text())
    assert body["gate"]["reasons"] == ["no_meaningful_improvement"] and body["promotionEvidence"] is False


def test_json_nan_in_a_run_file_cannot_produce_promotion_evidence(tmp_path):
    base, cand = _run(tmp_path, "b", "transformers"), _faster(_run(tmp_path, "c", "ctranslate2"))
    run = json.loads(open(cand, encoding="utf-8").read())
    run["paths"]["detailed"]["languages"]["en"]["wer"] = float("nan")
    open(cand, "w", encoding="utf-8").write(json.dumps(run))
    assert "NaN" in open(cand, encoding="utf-8").read()
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", cand, "--report", str(report)]) == 1
    body = json.loads(report.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert body["promotionEvidence"] is False and body["gate"]["reasons"] == ["malformed_run"]


def _unmeasured(_pid):
    return memory.PeakSampler(lambda: None, "process", "nvidia-smi", interval=60)


def _run_unmeasured(tmp_path, name, backend, step):
    path = _corpus(tmp_path) if not (tmp_path / "m.json").exists() else str(tmp_path / "m.json")
    out = tmp_path / f"{name}.json"
    assert cli.main(["run", "--manifest", path, "--out", str(out)],
                    build_engine=lambda: FakeEngine(path, backend), memory_factory=_unmeasured,
                    clock=_Clock(step)) == 0
    return str(out)


def test_compare_without_the_waiver_fails_on_unmeasured_memory(tmp_path):
    base = _run_unmeasured(tmp_path, "b", "transformers", 0.1)
    cand = _run_unmeasured(tmp_path, "c", "ctranslate2", 0.05)
    report = tmp_path / "r.json"
    assert cli.main(["compare", "--baseline", base, "--candidate", cand, "--report", str(report)]) == 1
    assert "memory_incomplete" in json.loads(report.read_text())["gate"]["reasons"]


def test_compare_with_the_waiver_promotes_on_latency_and_records_it(tmp_path):
    base = _run_unmeasured(tmp_path, "b", "transformers", 0.1)
    cand = _run_unmeasured(tmp_path, "c", "ctranslate2", 0.05)
    report = tmp_path / "r.json"
    argv = ["compare", "--baseline", base, "--candidate", cand, "--report", str(report), "--memory-unmeasured-ok"]
    assert cli.main(argv) == 0
    body = json.loads(report.read_text())
    assert body["promotionEvidence"] is True and body["policy"]["memoryUnmeasuredOk"] is True
    assert body["gate"]["memoryEvidence"] == "unmeasured"

def test_compare_tolerance_flag_is_plumbed_and_recorded(tmp_path):
    base = _run_unmeasured(tmp_path, "b", "transformers", 0.1)
    cand = _run_unmeasured(tmp_path, "c", "ctranslate2", 0.05)
    report = tmp_path / "r.json"
    argv = ["compare", "--baseline", base, "--candidate", cand, "--report", str(report),
            "--memory-unmeasured-ok", "--tolerance"]
    assert cli.main(argv) == 0
    body = json.loads(report.read_text())
    assert body["policy"]["tolerance"]["werAbs"] == 0.005
    assert body["gate"]["waivers"] == ["memory_unmeasured_ok", "tolerance"] and body["gate"]["tolerated"] == []
