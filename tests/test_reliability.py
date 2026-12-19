import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

os.environ["WHISPER_ENGINE"] = "echo"

import httpx  # noqa: E402
import pytest  # noqa: E402

import app as app_module  # noqa: E402
from engine import EchoEngine, is_fatal_cuda_error, is_out_of_memory  # noqa: E402
from inference import ClientDisconnected, InferenceScheduler, Overloaded, QueueExpired  # noqa: E402

OCTET = {"content-type": "application/octet-stream"}


class BlockingEngine:
    device = "cuda"
    model_loaded = True
    load_error = None
    healthy = True
    fatal_error = None

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = 0

    def transcribe(self, pcm, language, prompt):
        self.calls += 1
        self.started.set()
        assert self.release.wait(10)
        return "ok"

    def transcribe_detailed(self, pcm, language, prompt):
        return self.transcribe(pcm, language, prompt), []


async def _wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, "condition not reached"
        await asyncio.sleep(0.01)


def _install(engine, **kwargs):
    app_module.engine = engine
    app_module.scheduler = InferenceScheduler(**kwargs)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://t")


def test_health_responds_while_inference_is_blocked():
    async def scenario():
        eng = BlockingEngine()
        async with _install(eng) as client:
            task = asyncio.create_task(client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET))
            await _wait_for(eng.started.is_set)
            health = await asyncio.wait_for(client.get("/health"), 1)
            info = await asyncio.wait_for(client.get("/info"), 1)
            assert health.status_code == 200
            assert health.json()["busy"] is True
            assert health.json()["queueDepth"] == 0
            assert health.json()["inferenceAgeSeconds"] >= 0
            assert info.json()["busy"] is True
            eng.release.set()
            assert (await task).json() == {"text": "ok"}

    asyncio.run(scenario())


def test_overload_returns_429_after_one_running_and_three_waiting():
    async def scenario():
        eng = BlockingEngine()
        async with _install(eng) as client:
            tasks = [
                asyncio.create_task(client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET))
                for _ in range(4)
            ]
            await _wait_for(lambda: app_module.scheduler.snapshot()["queueDepth"] == 3)
            rejected = await client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET)
            assert rejected.status_code == 429
            health = await client.get("/health")
            assert health.status_code == 200
            eng.release.set()
            assert [(await t).status_code for t in tasks] == [200] * 4
            assert eng.calls == 4
            assert app_module.scheduler.snapshot()["busy"] is False

    asyncio.run(scenario())


def test_queued_cancelled_and_disconnected_requests_are_skipped():
    async def scenario():
        sched = InferenceScheduler()
        gate, started, ran = threading.Event(), threading.Event(), []

        def blocker():
            started.set()
            gate.wait(10)

        first = asyncio.create_task(sched.run(blocker))
        await _wait_for(started.is_set)

        async def gone():
            return True

        cancelled = asyncio.create_task(sched.run(lambda: ran.append("cancelled")))
        disconnected = asyncio.create_task(sched.run(lambda: ran.append("disc"), gone))
        survivor = asyncio.create_task(sched.run(lambda: ran.append("survivor") or "done"))
        await _wait_for(lambda: sched.snapshot()["queueDepth"] == 3)
        cancelled.cancel()
        with pytest.raises(ClientDisconnected):
            await disconnected
        gate.set()
        await first
        assert await survivor == "done"
        assert ran == ["survivor"]
        assert sched.snapshot() == {"busy": False, "queueDepth": 0, "inferenceAgeSeconds": None}

    asyncio.run(scenario())


def test_expired_queued_request_is_skipped():
    async def scenario():
        now = [0.0]
        sched = InferenceScheduler(queue_budget_seconds=30, clock=lambda: now[0])
        gate, started, ran = threading.Event(), threading.Event(), []

        def blocker():
            started.set()
            gate.wait(10)

        first = asyncio.create_task(sched.run(blocker))
        await _wait_for(started.is_set)
        stale = asyncio.create_task(sched.run(lambda: ran.append("stale")))
        await _wait_for(lambda: sched.snapshot()["queueDepth"] == 1)
        now[0] = 31.0
        try:
            with pytest.raises(QueueExpired):
                await asyncio.wait_for(stale, 1)
        finally:
            gate.set()
            await first
        assert ran == []

    asyncio.run(scenario())


def test_cancelled_running_request_keeps_its_slot_until_work_ends():
    async def scenario():
        sched = InferenceScheduler(max_waiting=0)
        gate, started = threading.Event(), threading.Event()

        def blocker():
            started.set()
            gate.wait(10)

        running = asyncio.create_task(sched.run(blocker))
        await _wait_for(started.is_set)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert sched.snapshot()["busy"] is True
        with pytest.raises(Overloaded):
            await sched.run(lambda: None)
        gate.set()
        await _wait_for(lambda: not sched.snapshot()["busy"])
        assert await sched.run(lambda: "free") == "free"

    asyncio.run(scenario())


def test_failed_job_cleans_up_busy_state():
    async def scenario():
        sched = InferenceScheduler()

        def boom():
            raise RuntimeError("bad")

        with pytest.raises(RuntimeError):
            await sched.run(boom)
        assert sched.snapshot() == {"busy": False, "queueDepth": 0, "inferenceAgeSeconds": None}

    asyncio.run(scenario())


def test_shutdown_does_not_wait_for_a_wedged_job():
    async def scenario():
        sched = InferenceScheduler()
        gate, started = threading.Event(), threading.Event()

        def wedged():
            started.set()
            gate.wait(10)

        task = asyncio.create_task(sched.run(wedged))
        await _wait_for(started.is_set)
        began = time.monotonic()
        sched.shutdown()
        assert time.monotonic() - began < 1
        gate.set()
        await task

    asyncio.run(scenario())


class FatalEngine(BlockingEngine):
    healthy = False
    fatal_error = "RuntimeError: CUDA error: unknown error"


def test_fatal_cuda_engine_makes_health_503_and_rejects_work():
    async def scenario():
        async with _install(FatalEngine()) as client:
            health = await client.get("/health")
            assert health.status_code == 503
            assert health.json()["fatal"] == FatalEngine.fatal_error
            assert (await client.get("/info")).json()["fatalError"] == FatalEngine.fatal_error
            post = await client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET)
            assert post.status_code == 503

    asyncio.run(scenario())


def test_oom_is_not_fatal_but_cuda_context_errors_are():
    oom = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    assert is_out_of_memory(oom) and not is_fatal_cuda_error(oom)
    assert is_fatal_cuda_error(RuntimeError("CUDA error: unknown error"))
    assert is_fatal_cuda_error(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert not is_fatal_cuda_error(ValueError("bad audio shape"))
    assert not is_fatal_cuda_error(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED"))
    assert not is_fatal_cuda_error(RuntimeError("CUDA error: cudaErrorMemoryAllocation"))


@pytest.fixture
def fake_whisper_runtime(monkeypatch):
    timers = []
    cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    torch = SimpleNamespace(cuda=cuda, float16="fp16", float32="fp32")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=lambda *a, **kw: object()))
    path = Path(__file__).resolve().parents[1] / "whisper_engine.py"
    spec = importlib.util.spec_from_file_location("test_whisper_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.config, "EXIT_ON_LOAD_FAILURE", True)
    monkeypatch.setattr(module.threading, "Timer",
                        lambda *args: SimpleNamespace(start=lambda: timers.append(args)))
    return module, module.WhisperEngine("same-model"), timers


def test_real_engine_fatal_inference_schedules_one_exit(fake_whisper_runtime):
    module, engine, timers = fake_whisper_runtime
    error = RuntimeError("CUDA error: unknown error")
    engine._record_inference_failure(error)
    engine._record_inference_failure(error)
    assert engine.healthy is False
    assert len(timers) == 1
    assert module.config.EXIT_ON_LOAD_FAILURE is True


def test_real_engine_oom_does_not_schedule_exit(fake_whisper_runtime):
    _, engine, timers = fake_whisper_runtime
    engine._record_inference_failure(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED"))
    assert engine.healthy is True
    assert timers == []


def test_real_engine_exit_switch_is_respected(fake_whisper_runtime):
    module, engine, timers = fake_whisper_runtime
    module.config.EXIT_ON_LOAD_FAILURE = False
    engine._record_inference_failure(RuntimeError("CUDA error: unknown error"))
    assert engine.healthy is False
    assert timers == []


def test_real_pipeline_failure_updates_health_before_rejecting_queued_work(fake_whisper_runtime):
    _, engine, timers = fake_whisper_runtime

    def poisoned(*args, **kwargs):
        raise RuntimeError("CUDA error: unknown error")

    engine._pipe = poisoned
    with pytest.raises(RuntimeError, match="CUDA error"):
        engine._infer_locked([], False, {})
    assert engine.fatal_error is not None
    assert len(timers) == 1
    with pytest.raises(app_module.HTTPException) as caught:
        app_module.engine = engine
        app_module._invoke(lambda pcm: pytest.fail("must not enter the model"), b"audio")
    assert caught.value.status_code == 503


def test_server_graceful_shutdown_has_a_finite_budget():
    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    assert '"--timeout-graceful-shutdown", "5"' in dockerfile


def test_real_uvicorn_shutdown_cancels_a_request_waiting_on_a_wedged_worker(monkeypatch):
    import uvicorn

    async def scenario():
        eng = BlockingEngine()
        monkeypatch.setattr(app_module, "_build_engine", lambda: eng)
        config = uvicorn.Config(app_module.app, host="127.0.0.1", port=0,
                                timeout_graceful_shutdown=0.1, log_level="critical")
        server = uvicorn.Server(config)
        serving = asyncio.create_task(server.serve())
        await _wait_for(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            request = asyncio.create_task(client.post("/v1/transcribe", content=b"\x01\x00"))
            try:
                await _wait_for(eng.started.is_set)
                server.should_exit = True
                await asyncio.wait_for(serving, 2)
                assert app_module.scheduler._stopped is True
            finally:
                eng.release.set()
                await asyncio.gather(request, return_exceptions=True)
                server.should_exit = True
                await asyncio.gather(serving, return_exceptions=True)

    asyncio.run(scenario())


def test_ordinary_failure_does_not_make_health_unhealthy():
    class FailingEngine(BlockingEngine):
        def transcribe(self, pcm, language, prompt):
            raise RuntimeError("CUDA out of memory")

    async def scenario():
        async with _install(FailingEngine()) as client:
            with pytest.raises(RuntimeError):
                await client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET)
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["busy"] is False

    asyncio.run(scenario())


def test_wedged_running_inference_turns_health_503_and_exits_once(monkeypatch):
    exits = []
    monkeypatch.setattr(app_module, "_exit_soon", lambda: exits.append(1))

    async def scenario():
        eng = BlockingEngine()
        app_module.engine = eng
        app_module.scheduler = app_module._build_scheduler(stall_seconds=0.2)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://t") as client:
            running = asyncio.create_task(client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET))
            await _wait_for(eng.started.is_set)
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            assert (await client.get("/health")).status_code == 200
            await _wait_for(lambda: exits, timeout=3)
            health = await client.get("/health")
            assert health.status_code == 503
            assert "stalled" in health.json()["fatal"]
            await asyncio.sleep(0.5)
            assert exits == [1]
            queued = await client.post("/v1/transcribe", content=b"\x01\x00", headers=OCTET)
            assert queued.status_code == 503
            eng.release.set()
            app_module.scheduler.shutdown()
            await _wait_for(lambda: not app_module.scheduler._watchdog.is_alive())

    asyncio.run(scenario())


def test_stall_exit_respects_exit_switch_and_slow_but_finishing_work_is_not_a_stall(monkeypatch):
    exits = []
    monkeypatch.setattr(app_module, "_exit_soon", lambda: exits.append(1))

    async def scenario():
        sched = app_module._build_scheduler(stall_seconds=0.3)
        assert await sched.run(lambda: time.sleep(0.1) or "ok") == "ok"
        await asyncio.sleep(0.5)
        assert sched.stalled is None and exits == []
        sched.shutdown()

    asyncio.run(scenario())
    monkeypatch.setattr(app_module.config, "EXIT_ON_LOAD_FAILURE", False)

    async def disabled():
        sched = app_module._build_scheduler(stall_seconds=0.1)
        gate = threading.Event()
        task = asyncio.create_task(sched.run(lambda: gate.wait(5)))
        await _wait_for(lambda: sched.stalled)
        assert exits == []
        gate.set()
        await task
        sched.shutdown()

    asyncio.run(disabled())


def test_real_server_wedged_inference_goes_503_exits_once_even_after_the_waiter_disconnects(monkeypatch):
    import uvicorn

    exits = []
    monkeypatch.setattr(app_module.config, "INFERENCE_STALL_SECONDS", 0.3, raising=False)
    monkeypatch.setattr(app_module.config, "EXIT_ON_LOAD_FAILURE", True)
    monkeypatch.setattr(app_module, "_exit_soon", lambda: exits.append(1), raising=False)

    async def scenario():
        eng = BlockingEngine()
        monkeypatch.setattr(app_module, "_build_engine", lambda: eng)
        server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=0,
                                               timeout_graceful_shutdown=0.1, log_level="critical"))
        serving = asyncio.create_task(server.serve())
        await _wait_for(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                wedged = asyncio.create_task(client.post("/v1/transcribe", content=b"\x01\x00"))
                await _wait_for(eng.started.is_set)
                wedged.cancel()  # the waiter leaves; the model call is still running
                await asyncio.gather(wedged, return_exceptions=True)
                assert (await client.get("/health")).status_code == 200
                end = time.monotonic() + 5
                while (await client.get("/health")).status_code == 200:
                    assert time.monotonic() < end, "wedged inference never turned health 503"
                    await asyncio.sleep(0.05)
                health = await client.get("/health")
                assert "stalled" in health.json()["fatal"]
                await asyncio.sleep(0.6)
                assert exits == [1]
                assert (await client.post("/v1/transcribe", content=b"\x01\x00")).status_code == 503
        finally:
            eng.release.set()
            server.should_exit = True
            await asyncio.gather(serving, return_exceptions=True)
        assert not app_module.scheduler._watchdog.is_alive()

    asyncio.run(scenario())


MIB = 1024 * 1024


async def _asgi_post(path, chunks=(), content_length=None, block=False, query=b""):
    """Drives the app with a raw ASGI receive so tests can see exactly how much it reads."""
    sent, state = [], {"calls": 0}
    pending = list(chunks)

    async def receive():
        state["calls"] += 1
        if block:
            await asyncio.Event().wait()
        if pending:
            body = pending.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(pending)}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    headers = [(b"content-type", b"application/octet-stream")]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "path": path, "raw_path": path.encode(), "query_string": query, "headers": headers,
             "client": ("t", 1), "server": ("t", 80), "scheme": "http", "root_path": ""}
    task = asyncio.create_task(app_module.app(scope, receive, send))
    return task, sent, state


def _status(sent):
    return next((m["status"] for m in sent if m["type"] == "http.response.start"), None)


def test_oversized_declared_body_is_413_before_any_audio_is_received():
    async def scenario():
        _install(BlockingEngine())
        task, sent, state = await _asgi_post("/v1/transcribe", [b"x"], content_length=64 * MIB)
        await asyncio.wait_for(task, 2)
        assert _status(sent) == 413 and state["calls"] == 0

    asyncio.run(scenario())


def test_chunked_body_is_cut_off_at_the_limit_without_buffering_the_rest():
    async def scenario():
        _install(BlockingEngine())
        chunks = [b"\x01\x00" * (MIB // 2)] * 40  # 40 MiB, no Content-Length
        task, sent, state = await _asgi_post("/v1/transcribe", chunks)
        await asyncio.wait_for(task, 5)
        assert _status(sent) == 413
        assert state["calls"] <= app_module.config.MAX_PCM_BYTES // MIB + 2

    asyncio.run(scenario())


def test_saturated_intake_is_rejected_before_receiving_and_permits_are_released(monkeypatch):
    monkeypatch.setattr(app_module.config, "MAX_INTAKE", 2, raising=False)

    async def scenario():
        eng = BlockingEngine()
        eng.release.set()
        _install(eng)
        stuck = [await _asgi_post("/v1/transcribe", block=True) for _ in range(2)]
        await _wait_for(lambda: all(s[2]["calls"] == 1 for s in stuck))
        task, sent, state = await _asgi_post("/v1/transcribe", [b"\x01\x00"])
        await asyncio.wait_for(task, 2)
        assert _status(sent) == 429 and state["calls"] == 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://t") as client:
            assert (await asyncio.wait_for(client.get("/health"), 1)).status_code == 200
        for task, _, _ in stuck:
            task.cancel()
        await asyncio.gather(*(t for t, _, _ in stuck), return_exceptions=True)
        ok, sent, _ = await _asgi_post("/v1/transcribe", [b"\x01\x00"])
        await asyncio.wait_for(ok, 2)
        assert _status(sent) == 200

    asyncio.run(scenario())


def test_client_disconnect_while_uploading_releases_the_intake_permit(monkeypatch):
    monkeypatch.setattr(app_module.config, "MAX_INTAKE", 1, raising=False)

    async def scenario():
        eng = BlockingEngine()
        eng.release.set()
        _install(eng)
        task, sent, _ = await _asgi_post("/v1/transcribe", [b"\x01\x00"] * 2 + [])
        await asyncio.wait_for(task, 2)  # body ends in a disconnect after the chunks, never completing
        again, sent2, _ = await _asgi_post("/v1/transcribe", [b"\x01\x00"])
        await asyncio.wait_for(again, 2)
        assert _status(sent2) == 200

    asyncio.run(scenario())


@pytest.mark.parametrize("path,expected", [
    ("/v1/transcribe", b"[echo]"),
    ("/v1/transcribe/detailed", b"[echo]"),
])
def test_normal_audio_is_unchanged_plain_and_detailed(path, expected):
    async def scenario():
        _install(EchoEngine())
        chunks = [b"\x01\x00" * 16000] * 3  # 3 s of 16 kHz audio, chunked
        task, sent, _ = await _asgi_post(path, chunks)
        await asyncio.wait_for(task, 5)
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        assert _status(sent) == 200 and expected in body

    asyncio.run(scenario())
