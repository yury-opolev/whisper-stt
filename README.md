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

## HTTP API

Inference runs on one daemon worker, with at most one running request and three
waiting requests. Health and metadata requests remain responsive during inference.
A full queue returns 429 with `Retry-After`; a request queued longer than 30 seconds
returns 504 without starting inference. Disconnected/cancelled queued requests are
skipped. Cancelling a running request does not free its slot until inference ends.
The server bounds graceful shutdown to five seconds without joining a wedged worker.

`/health` and `/info` expose `busy`, `queueDepth`, and `inferenceAgeSeconds`.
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
