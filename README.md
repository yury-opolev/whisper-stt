# whisper-stt

Whisper speech-to-text sidecar for [Cortex](https://github.com/yury-opolev/cortex).
A small FastAPI service wrapping HF Transformers `whisper-large-v3-turbo`.

- **Docker (CUDA)** on the Linux/Windows-WSL host (today).
- **Native venv (MPS)** on Apple Silicon (later) — same code, `scripts/run-native.sh`.

Cortex talks to it purely over HTTP, so where it runs is just one config value
(`RemoteSpeechToText` `BaseAddress`).

## Source quality

CI and image publishing enforce inclusive limits: complexity **15**, function
code lines **80**, class code lines **500**, declared parameters **6**. Under
`tests/`, only size and parameter limits double to **160/1000/12**.

Run `python scripts/source_quality.py check` locally; use `report --report report.json`
to inventory every Python source. Parsing/tokenization excludes comments, blank
lines and docstrings. Multiline literal lines count. Complexity is one plus
conditionals, loops, exception handlers, assertions, Boolean alternatives,
comprehension generators/filters and nondefault match cases/guards. Nested
functions/lambdas are measured separately. Implicit method `self`/`cls` is not a
declared input; static-method parameters and variadics count.

The standard-library checker is vendored identically in both speech repositories
so each independent CI can run offline without cross-repository credentials.
It never imports speech engines, loads models or needs a GPU.
`quality/baseline.json` allows only existing violations at their recorded values.
PR CI rejects additional/increased allowances. Reduce allowances after refactoring
with `python scripts/source_quality.py ratchet`; `create-baseline` is bootstrap-only
and refuses overwriting. Run checker regressions with
`python -m unittest discover -s tests -p test_source_quality.py`.

## Optional CTranslate2 backend and quality gate (off by default)

Default behavior is unchanged: HF Transformers `openai/whisper-large-v3-turbo`, FP16 on
CUDA. The weights are pinned to the verified public revision
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9` (`WHISPER_MODEL_REVISION`), and
`requirements.txt` is frozen (Torch 2.6.0+cu124, Transformers 5.15.1, FastAPI 0.141.1,
uvicorn 0.52.4, numpy 2.2.6, pydantic 2.13.4, huggingface-hub 1.28.0, accelerate 1.15.0 —
the newest accelerate supporting the image's Python 3.10) to avoid rebuild drift.

An experimental faster-whisper/CTranslate2 engine (`ct2_engine.py`) serves the **same
checkpoint** on CUDA in FP16 behind the same scheduler and HTTP contract (16 kHz PCM,
silence gate, auto/explicit language, ignored prompt, `(text, tokens)` results). It is
opt-in at build **and** runtime:

```bash
docker build --build-arg WHISPER_BACKEND=ctranslate2 -t whisper-stt:ct2 .
```

Releases publish both backends from the same commit: `ghcr.io/yury-opolev/whisper-stt:0.1.<n>`
(also `0.1`, `latest`; Transformers) and `ghcr.io/yury-opolev/whisper-stt:0.1.<n>-ct2` (also
`0.1-ct2`, `latest-ct2`; CTranslate2). Consumers pin one by digest after the gate below passes.

The build installs `requirements-ct2.txt` (faster-whisper 1.2.1, ctranslate2 **4.6.0**, the
CUDA 12.4 build matching this image's base; 4.9.x targets CUDA 12.8), converts
`MODEL_ID@MODEL_REVISION` to FP16 CTranslate2 weights, writes `cortex-ct2.json` revision
metadata and drops the source cache. The converter is given the local snapshot of the pinned commit (resolved via `snapshot_download`, or the offline cache) and runs with `HF_HUB_OFFLINE=1`, so config/tokenizer/weights cannot resolve to `main`. The source cache is then discarded, so the image holds one model and runs offline. At
startup the engine validates that metadata (model, revision, FP16) and CUDA; any mismatch,
unknown `WHISPER_BACKEND`, or missing CUDA fails startup — there is no fallback to another
backend, CPU or precision. INT8 and smaller models are not supported.

Decoding is explicit single-pass greedy, recorded in `ct2_engine.DECODING_SETTINGS` and
reported by `/info` (`decoding`): `beam_size=1`, `best_of=1`, `temperature=0.0`,
`condition_on_previous_text=False`, and the no-speech / compression-ratio / log-prob
thresholds disabled (`None`), because the Transformers baseline applies none of them.
A CTranslate2 `CUDA failed with error ...` failure is a sticky fatal CUDA error (out of
memory is checked first and is not fatal); the process exits once for a container restart.
`/info` reports the real `backend`, `modelRevision` and `computeType` (`echo` for the test engine).

**Status: implemented, not validated. The candidate image is unverified until a GPU smoke
test passes.** No real inference, model conversion, container build or ctranslate2 4.6.0
runtime check (numpy/cuDNN compatibility) has been run, and no quality/latency/memory claim
is made. The default image and behavior are unchanged.

### Comparison harness (`evaluation/`)

Offline, no network, no audio upload, content-free output. You supply a manifest of consented
16 kHz mono 16-bit WAVs written by a person with true references, English and Russian:
`{"clips": [{"file", "language": "en"|"ru", "reference", "consent": true, "category"}]}`.
`category` is `speech` (default) or `non_speech` (silence/noise); only explicit `non_speech`
clips may — and must — have an empty reference. The corpus needs at least **20 speech clips
per language (a floor that cannot be lowered)** and 10 non-speech clips.

```bash
python -m evaluation validate --manifest corpus/manifest.json
WHISPER_BACKEND=transformers python -m evaluation run --manifest corpus/manifest.json --out base.json
WHISPER_BACKEND=ctranslate2  python -m evaluation run --manifest corpus/manifest.json --out cand.json
python -m evaluation compare --baseline base.json --candidate cand.json --report report.json
```

Each backend runs in its own process (one GPU model at a time). Both production entry points
are measured and labeled: `detailed` (word-timed: partial passes and the default final pass)
and `plain` (the opt-in plain final pass). The gate judges `detailed` and requires:
a pinned-revision **Transformers baseline** and **CTranslate2 candidate** (swapped, self or
unpinned runs cannot pass), the candidate's recorded greedy decoding, the same corpus, CUDA,
measured p50/p95 latency, and no per-language WER, speech-hallucination, non-speech
hallucination or word-alignment regression. The candidate must also be **no slower in any
language at p50 or p95, use no more per-process peak memory, and be meaningfully better in at
least one dimension: every language's p50 and p95 at least 15% faster, or peak memory at least
15% lower** (`policy.minImprovement`); a speed-up never offsets a quality regression. Run files
with non-finite or negative numbers, or impossible counts (aligned or hallucinated greater
than samples, WER inconsistent with its counts) are `malformed_run` and never promote. Plain-pass regressions are reported separately
under `plainFinalPass` and must be checked before enabling `speech.stt.finalPass: plain`.

GPU memory is the **per-process** peak for the benchmark PID from
`nvidia-smi --query-compute-apps`, sampled throughout the run, with scope/source/completeness
recorded in the run file. Whole-GPU `memory.used` is not a per-model peak and is never
accepted. Where per-process memory is N/A (for example WSL, or a container that cannot see
the PID) the measurement is incomplete and the gate **fails**; there is no fallback metric.
**Language.** `run` sends `--language` (default `auto`, the sidecar default `WHISPER_LANGUAGE`)
and records it as `language` in the run file; the gate rejects baseline/candidate pairs with
different languages (`language_mismatch`). Production sends whatever the Cortex speech
configuration sets, so a deployment with a fixed language (e.g. `ru`) must run the evaluation
with that same `--language`; `auto` evidence does not vouch for a configured-language
deployment. **Docker Desktop/WSL:** per-process GPU memory is typically N/A there, so by
default the memory gate fails and no promotion evidence is produced. `compare
--memory-unmeasured-ok` is an explicit waiver for such hosts: a run without per-process memory
is reported as `memoryEvidence: "unmeasured"` instead of failing, memory can then neither
regress nor carry promotion, so every language's p50 and p95 latency must be at least 15%
better. The waiver is recorded in the report (`policy.memoryUnmeasuredOk`, `gate.waivers`);
without the flag nothing changes. Hosts where `nvidia-smi` lists the benchmark PID (native
Linux) should not use it. Run the evaluation inside the image (the `evaluation/` package is in
the image; mount the corpus).

**Tolerance (opt-in).** `compare --tolerance` (default off; strict behaviour is unchanged) lets
per-language WER regress by at most +0.005 absolute and the non-speech hallucination rate by at
most +0.10 absolute; those are not failures but are listed in `gate.tolerated`
(e.g. `accuracy_regression:en`). Speech hallucination and alignment stay strict. When anything
was tolerated, latency must carry it: every language's p50 at least 30% faster (else
`insufficient_improvement_for_tolerance`), plus the normal rules (no latency regression, p95 and
p50 at least 15% faster); memory cannot carry tolerance. Recorded as `policy.tolerance` and
`gate.waivers` including `tolerance`.
**Synthetic corpus.** `python scripts/build_synthetic_corpus.py --out <folder>` builds a
gate-sized corpus (24 en + 24 ru sentences, 12 non-speech clips) from a running uni-voices TTS
sidecar (`--tts-url`, default `http://127.0.0.1:8000`; Kokoro for English, Silero for Russian)
plus generated silence/noise/hum/clicks. References are the synthesized script text, so they
are true by construction, and the manifest is marked `"synthetic": true`. It is clean read TTS
speech, not recorded human speech: quote its results as such. Keep the folder outside git.

**Open-data corpus (recorded human speech).**
`python scripts/build_open_corpus.py --out <folder> --opus` needs no TTS sidecar and no token. It
takes a seeded sample of up to `--per-language` (300) clips of at most 30 s from the Google
[FLEURS](https://huggingface.co/datasets/google/fleurs) `en_us` and `ru_ru` test splits
(CC-BY-4.0; references are the `raw_transcription` column), plus `--noise-clips` (60)
[ESC-50](https://github.com/karolpiczak/ESC-50) environmental sounds (CC BY-NC 3.0: private
evaluation only; no human or animal voices) and the 12 generated silence/noise clips. Audio is
resampled to 16 kHz mono with `ffmpeg` (on `PATH`, built with libopus). Speech clips are leveled
to about -23 dBFS RMS (peak-limited), as Discord's automatic gain control would, because many FLEURS
recordings are quiet enough to be dropped by the silence gate. `--opus` round-trips
every clip through libopus as Discord sends it (48 kHz stereo, 64 kbps VBR, 20 ms frames).
Each clip records `source` and `license`, and `ATTRIBUTION.txt` is written beside the manifest.
FLEURS references contain digits, so absolute WER includes number-formatting differences; compare
backends on the same corpus. Keep the folder outside git.

The report records the effective policy (`policy`). Exit code 1 means the gate failed and the
report then sets `promotionEvidence: false`. The backend stays off by default until a real
corpus passes.
## HTTP API

Inference runs on one daemon worker, with at most one running request and three
waiting requests. Health and metadata requests remain responsive during inference.
A full queue returns 429 with `Retry-After`; a request queued longer than 30 seconds
returns 504 without starting inference. Disconnected/cancelled queued requests are
skipped. Cancelling a running request does not free its slot until inference ends.
The server bounds graceful shutdown to five seconds without joining a wedged worker.
Request bodies are read incrementally and capped at WHISPER_MAX_PCM_BYTES (default 8 MiB, over four minutes of 16 kHz mono): larger ones get 413 without being buffered. At most WHISPER_MAX_INTAKE (default 8) requests are in flight; more get 429 before their body is read, and a permit is released when the request ends, is cancelled or the client disconnects.

`/health` and `/info` expose `busy`, `queueDepth`, and `inferenceAgeSeconds`.
A single inference running longer than `WHISPER_INFERENCE_STALL_SECONDS` (default 120, 0
disables) is a wedged worker: health turns 503 (`fatal`: "inference stalled"), new and
queued work gets 503, and the same gated deferred exit as a fatal CUDA error runs once.
A fatal CUDA context makes health fail and schedules one deferred process exit
when `WHISPER_EXIT_ON_LOAD_FAILURE` is enabled, allowing the existing container
restart policy to recover. Out-of-memory is reported as an inference failure, not
sticky fatal health. Normal idle model eviction remains healthy. No model,
precision, language-detection or decoding settings change.

Audio is the raw request **body**: 16 kHz mono signed-16-bit little-endian PCM.
`language` (ISO-639-1 or `auto`) and `prompt` are optional query params.

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/health` | — | `{ "loaded": bool, "healthy": bool, "error"? }` — **503** when the last model load failed |
| GET | `/info` | — | `{ "version", "modelId", "device", "modelLoaded", "loadError" }` where `device ∈ {cuda, mps, cpu}` |
| POST | `/v1/transcribe` | PCM | `{ "text": "..." }` or `204` (no speech) |
| POST | `/v1/transcribe/detailed` | PCM | `{ "text", "tokens": [{text,startMs,endMs}] }` or `204` |

`device == "cpu"` is logged loudly and surfaced in `/info` — a CPU fallback means
slow transcripts and should never pass silently.

`healthy` is deliberately **not** the same as `loaded`. The idle reaper releases the
model from VRAM after `WHISPER_IDLE_UNLOAD_SECONDS`, so `loaded: false` is a normal
resting state that reloads on the next request. Only a *failed load attempt* sets
`healthy: false` and answers `503`, which is what the container `HEALTHCHECK` keys on.

This distinction matters: a host GPU driver update can invalidate the CUDA context
underneath a long-running container, after which every reload raises
`CUDA error: unknown error` and never recovers in-process. When that happens after a
previously successful load, the process exits so the container restart policy rebuilds
the context (disable with `WHISPER_EXIT_ON_LOAD_FAILURE=0`). A cold-boot failure is
excluded from that path, so a genuinely broken image cannot crash-loop on it.

## Run

### Docker (CUDA)
```bash
docker build -t whisper-stt:latest .
docker run --rm --gpus all -p 127.0.0.1:5300:8000 whisper-stt:latest
```

### Native (Apple Silicon / MPS)
```bash
PORT=5300 ./scripts/run-native.sh
```

## Develop / test (GPU-free)

Tests run against an `EchoEngine` stand-in, so no GPU or weights are needed:
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Layout

| File | Responsibility |
|---|---|
| `app.py` | FastAPI routes (HTTP surface) |
| `engine.py` | `TranscriptionEngine` protocol + GPU-free `EchoEngine` |
| `whisper_engine.py` | Real `WhisperEngine` (HF Transformers; cuda→mps→cpu) |
| `audio.py` | PCM s16le → float32 @16 kHz |
| `models.py` | pydantic request/response DTOs (the wire contract) |
| `config.py` | model id / sample rate / decoding defaults (env-overridable) |
| `scripts/prefetch_models.py` | bake weights at Docker build |
| `scripts/run-native.sh` | native-Mac launcher |

Published to GHCR as `ghcr.io/yury-opolev/whisper-stt:0.1` by `.github/workflows/release.yml`.
