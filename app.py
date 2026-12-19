"""FastAPI surface for the Whisper STT sidecar.

Routes (the contract Cortex's RemoteSpeechToText calls):
  GET  /health                     -> readiness, fatal state and inference progress | 503
  GET  /info                       -> model metadata and inference progress
  POST /v1/transcribe              -> { text } | 204
  POST /v1/transcribe/detailed     -> { text, tokens[] } | 204

Audio is the raw request body: 16 kHz mono signed-16-bit little-endian PCM.
`language` and `prompt` are optional query params.
"""
import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

import backend
import config
import logging
import threading

from inference import ClientDisconnected, InferenceScheduler, Overloaded, QueueExpired, ShuttingDown, Stalled
from models import DetailedResponse, InfoResponse, Token, TranscribeResponse

log = logging.getLogger("whisper-stt")

_VERSION = json.loads((Path(__file__).parent / "version.json").read_text()).get("version", "0.0.0")

# Module-level engine handle, populated on startup.
engine = None
scheduler: InferenceScheduler | None = None
_intake = 0  # requests in flight; only touched on the event loop, so no lock


def _build_engine():
    """Pick exactly one engine. WHISPER_ENGINE=echo is the GPU-free stand-in (tests/CI);
    otherwise Transformers by default, or CTranslate2 only when WHISPER_BACKEND opts in."""
    kind = backend.resolve_engine_kind()
    if kind == "echo":
        from engine import EchoEngine

        return EchoEngine()
    if kind == "ctranslate2":
        from ct2_engine import build_ct2_engine

        return build_ct2_engine()
    from whisper_engine import WhisperEngine

    return WhisperEngine(
        config.MODEL_ID, idle_unload_seconds=config.IDLE_UNLOAD_SECONDS, revision=config.MODEL_REVISION
    )


def _exit_soon() -> None:
    # Deferred so in-flight responses (health 503) can still be delivered.
    timer = threading.Timer(1.0, lambda: os._exit(1))
    timer.daemon = True
    timer.start()


def _on_stall(message: str) -> None:
    log.critical("whisper-stt %s - exiting so the container restarts", message)
    if config.EXIT_ON_LOAD_FAILURE:
        _exit_soon()


def _build_scheduler(stall_seconds: float | None = None) -> InferenceScheduler:
    return InferenceScheduler(
        stall_seconds=config.INFERENCE_STALL_SECONDS if stall_seconds is None else stall_seconds,
        on_stall=_on_stall,
    )


def _fatal() -> str | None:
    return getattr(engine, "fatal_error", None) or (scheduler.stalled if scheduler is not None else None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine, scheduler
    # Model load is blocking; keep it off the event loop.
    engine = await asyncio.to_thread(_build_engine)
    scheduler = _build_scheduler()
    try:
        yield
    finally:
        # Uvicorn bounds connection shutdown; this daemon worker is not joined.
        scheduler.shutdown()


app = FastAPI(title="whisper-stt", lifespan=lifespan)


def _inference_state() -> dict:
    return scheduler.snapshot() if scheduler is not None else {
        "busy": False,
        "queueDepth": 0,
        "inferenceAgeSeconds": None,
    }


@app.get("/health")
def health(response: Response):
    """Liveness AND model-readiness for the container healthcheck.

    Previously this returned `{"loaded": engine is not None}` — the engine *object*,
    which exists from startup no matter what state the model is in. So it answered
    `{"loaded": true}` for two days (2026-08-17→19) while every transcription failed
    with a dead CUDA context, and Docker went on reporting the container healthy.

    `loaded` now means the model is actually resident. `healthy` is the signal the
    healthcheck keys on, and is deliberately NOT the same thing: an idle-unloaded
    model is healthy and reloads on demand. Failed loads and fatal CUDA errors are
    unhealthy. Unhealthy answers 503 so the Dockerfile HEALTHCHECK (which asserts
    status == 200) actually fails.
    """
    loaded = bool(getattr(engine, "model_loaded", engine is not None))
    error = getattr(engine, "load_error", None)
    fatal = _fatal()
    healthy = engine is not None and getattr(engine, "healthy", True) and fatal is None

    if not healthy:
        response.status_code = 503

    body = {"loaded": loaded, "healthy": healthy, **_inference_state()}
    if error:
        body["error"] = error
    if fatal:
        body["fatal"] = fatal
    return body


@app.get("/info", response_model=InfoResponse)
def info():
    return InfoResponse(
        version=_VERSION,
        modelId=config.MODEL_ID,
        device=getattr(engine, "device", "unknown"),
        modelLoaded=getattr(engine, "model_loaded", True),
        loadError=getattr(engine, "load_error", None),
        fatalError=_fatal(),
        backend=getattr(engine, "backend", "transformers"),
        modelRevision=getattr(engine, "model_revision", None),
        computeType=getattr(engine, "compute_type", None),
        decoding=getattr(engine, "decoding_settings", None),
        **_inference_state(),
    )


async def _run_inference(request: Request, call: Callable[[bytes], object]):
    """Read the body, then run `call` on the single inference worker.

    Overload -> 429 (retryable, not a failure of the engine); a dead CUDA context
    -> 503; a request that waited past the queue budget -> 504.
    """
    if _fatal():
        raise HTTPException(status_code=503, detail="engine has a fatal CUDA error")
    global _intake
    if _intake >= config.MAX_INTAKE:  # before touching the body: a flood must not buffer audio
        raise HTTPException(status_code=429, detail="transcriber busy", headers={"Retry-After": "5"})
    _intake += 1
    try:
        return await _infer(request, call)
    finally:
        _intake -= 1


async def _read_pcm(request: Request) -> bytes:
    """Body bytes, refusing more than MAX_PCM_BYTES (413) as they arrive."""
    limit = config.MAX_PCM_BYTES
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail="audio too large")
    body = bytearray()
    try:
        async for chunk in request.stream():
            body += chunk
            if len(body) > limit:
                raise HTTPException(status_code=413, detail="audio too large")
    except ClientDisconnect:
        raise HTTPException(status_code=499, detail="client disconnected")
    return bytes(body)


async def _infer(request: Request, call: Callable[[bytes], object]):
    pcm = await _read_pcm(request)
    try:
        return await scheduler.run(lambda: _invoke(call, pcm), request.is_disconnected)
    except Overloaded:
        raise HTTPException(status_code=429, detail="transcriber busy", headers={"Retry-After": "5"})
    except Stalled:
        raise HTTPException(status_code=503, detail="inference stalled")
    except QueueExpired:
        if scheduler.stalled:
            raise HTTPException(status_code=503, detail="inference stalled")
        raise HTTPException(status_code=504, detail="queued too long")
    except ShuttingDown:
        raise HTTPException(status_code=503, detail="shutting down")
    except ClientDisconnected:
        raise HTTPException(status_code=499, detail="client disconnected")


def _invoke(call, pcm):
    if getattr(engine, "fatal_error", None):
        raise HTTPException(status_code=503, detail="engine has a fatal CUDA error")
    return call(pcm)


@app.post("/v1/transcribe")
async def transcribe(
    request: Request,
    language: str = config.DEFAULT_LANGUAGE,
    prompt: str | None = None,
):
    text = await _run_inference(
        request, lambda pcm: engine.transcribe(pcm, language, prompt or config.DEFAULT_PROMPT)
    )
    if text is None:
        return Response(status_code=204)
    return TranscribeResponse(text=text)


@app.post("/v1/transcribe/detailed", response_model=DetailedResponse)
async def transcribe_detailed(
    request: Request,
    language: str = config.DEFAULT_LANGUAGE,
    prompt: str | None = None,
):
    text, tokens = await _run_inference(
        request, lambda pcm: engine.transcribe_detailed(pcm, language, prompt or config.DEFAULT_PROMPT)
    )
    if text is None:
        return Response(status_code=204)
    return DetailedResponse(
        text=text,
        tokens=[Token(text=t, startMs=s, endMs=e) for (t, s, e) in tokens],
    )
