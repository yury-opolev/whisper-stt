"""Offline comparison CLI: validate a corpus, run ONE backend, compare two run files.

    python -m evaluation validate --manifest corpus/manifest.json
    WHISPER_BACKEND=transformers python -m evaluation run --manifest M --out base.json
    WHISPER_BACKEND=ctranslate2  python -m evaluation run --manifest M --out cand.json
    python -m evaluation compare --baseline base.json --candidate cand.json --report report.json
    python -m evaluation compare ... --memory-unmeasured-ok   # Docker Desktop/WSL waiver, recorded
    python -m evaluation compare ... --tolerance              # bounded accuracy tolerance, recorded

Runs happen in separate processes so only one GPU model is ever loaded. Audio never leaves
the machine and output contains counts and timings only. The per-language minimum has a
hard floor (20) that cannot be lowered. Exit codes: 0 ok, 1 gate failed, 2 unusable input.
"""
import argparse
import json
import os
import sys
import time

from evaluation import gate, manifest, memory, runner


def _default_build_engine():
    import app

    return app._build_engine()


def _load(args):
    corpus = manifest.load_manifest(args.manifest)
    manifest.require_coverage(corpus, args.min_per_language)
    return corpus


def _validate(args, build_engine, memory_factory) -> int:
    corpus = _load(args)
    counts = {lang: sum(s.category == "speech" and s.language == lang for s in corpus.samples)
              for lang in manifest.LANGUAGES}
    counts["non_speech"] = sum(s.category == "non_speech" for s in corpus.samples)
    print(json.dumps({"clips": counts, "fingerprint": corpus.fingerprint}))
    return 0


def _run(args, build_engine, memory_factory) -> int:
    corpus = _load(args)
    paths = tuple(p for p in args.paths.split(",") if p)
    if not paths or any(p not in runner.PATHS for p in paths):
        raise ValueError(f"--paths must be a comma list of {runner.PATHS}")
    result = runner.run_backend(
        build_engine(), corpus, memory=memory_factory(os.getpid()), paths=paths,
        language=args.language, clock=args.clock,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return 0


def _compare(args, build_engine, memory_factory) -> int:
    with open(args.baseline, encoding="utf-8") as b, open(args.candidate, encoding="utf-8") as c:
        baseline, candidate = json.load(b), json.load(c)
    waived = args.memory_unmeasured_ok
    result = gate.evaluate_gate(baseline, candidate, args.min_per_language, memory_unmeasured_ok=waived,
                                tolerance=args.tolerance)
    with open(args.report, "w", encoding="utf-8") as handle:
        report = gate.build_report(baseline, candidate, result, args.min_per_language, memory_unmeasured_ok=waived,
                                   tolerance=args.tolerance)
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(result))
    return 0 if result["passed"] else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler, flags in (
        ("validate", _validate, ["manifest"]),
        ("run", _run, ["manifest", "out"]),
        ("compare", _compare, ["baseline", "candidate", "report"]),
    ):
        command = sub.add_parser(name)
        command.set_defaults(handler=handler)
        for flag in flags:
            command.add_argument(f"--{flag}", required=True)
        command.add_argument("--min-per-language", type=int, default=manifest.MIN_PER_LANGUAGE)
    sub.choices["run"].add_argument("--paths", default=",".join(runner.PATHS))
    sub.choices["run"].add_argument("--language", default="auto")
    sub.choices["compare"].add_argument(
        "--memory-unmeasured-ok", action="store_true",
        help="Docker Desktop/WSL waiver: report missing per-process GPU memory as unmeasured "
             "instead of failing; latency alone must then carry promotion. Recorded in the report.",
    )
    sub.choices["compare"].add_argument(
        "--tolerance", action="store_true",
        help="Opt-in tolerance: per-language WER up to +0.5 pp and non-speech hallucination up to +10 pp "
             "are listed as tolerated instead of failing, if every language's p50 is also 30% faster. "
             "Recorded in the report.",
    )
    return parser

def main(argv=None, build_engine=_default_build_engine, memory_factory=memory.process_sampler,
         clock=time.perf_counter) -> int:
    args = _parser().parse_args(argv)
    args.clock = clock  # injectable so tests measure deterministic latencies
    try:
        return args.handler(args, build_engine, memory_factory)
    except (manifest.ManifestError, ValueError, OSError) as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        return 2
