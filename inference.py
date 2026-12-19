"""Single-worker, bounded-admission scheduler for blocking inference.

Torch-free so CI covers it with fake engines. Exactly one daemon worker thread runs
jobs one at a time (one model, one GPU). At most `1 running + max_waiting waiting`
jobs are admitted; the rest are rejected immediately (`Overloaded` -> HTTP 429).

A job's admission slot is released only when the worker finishes (or skips) it, never
when the client cancels: a cancelled running job still occupies the GPU. Queued jobs
that were cancelled, whose client disconnected, or that waited past the queue budget
are skipped without touching the model. The worker is a daemon thread and shutdown
never joins it, so a wedged inference cannot block process shutdown.

A running job older than `stall_seconds` is a wedged inference: a daemon watchdog flags it
once (`stalled`) and calls `on_stall` once. The age comes from the worker, so a client
cancelling its wait never resets it.
"""
import asyncio
import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Awaitable, Callable

DISCONNECT_POLL_SECONDS = 0.25


class Overloaded(Exception):
    """Admission limit reached."""


class QueueExpired(Exception):
    """The job waited longer than the queue budget and was never started."""


class ShuttingDown(Exception):
    """The scheduler was stopped before the job ran."""


class Stalled(Exception):
    """The running inference exceeded the stall budget."""


class ClientDisconnected(Exception):
    """The client closed the connection while awaiting inference."""


class _Job:
    def __init__(self, fn: Callable[[], Any], enqueued: float):
        self.fn = fn
        self.enqueued = enqueued
        self.future: Future = Future()


class InferenceScheduler:
    def __init__(
        self,
        max_waiting: int = 3,
        queue_budget_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        stall_seconds: float = 0.0,
        on_stall: Callable[[str], None] | None = None,
    ):
        self._capacity = 1 + max_waiting
        self._budget = queue_budget_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._admitted = 0
        self._running_since: float | None = None
        self._stopped = False
        self._stall_seconds = stall_seconds
        self._on_stall = on_stall
        self._stalled: str | None = None
        self._stop_event = threading.Event()
        self._watchdog: threading.Thread | None = None
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="inference-worker", daemon=True)
        self._worker.start()
        if stall_seconds > 0:
            self._watchdog = threading.Thread(target=self._watch, name="inference-watchdog", daemon=True)
            self._watchdog.start()

    @property
    def stalled(self) -> str | None:
        return self._stalled

    def snapshot(self) -> dict:
        with self._lock:
            running = self._running_since is not None
            age = self._clock() - self._running_since if running else None
            return {
                "busy": running,
                "queueDepth": self._admitted - (1 if running else 0),
                "inferenceAgeSeconds": age,
            }

    async def run(
        self,
        fn: Callable[[], Any],
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> Any:
        job = self._admit(fn)
        waiter = asyncio.wrap_future(job.future)
        try:
            while True:
                done, _ = await asyncio.wait({waiter}, timeout=DISCONNECT_POLL_SECONDS)
                if done:
                    return waiter.result()
                if self._stalled:
                    job.future.cancel()
                    waiter.cancel()
                    raise Stalled(self._stalled)
                if self._clock() - job.enqueued > self._budget and job.future.cancel():
                    waiter.cancel()
                    raise QueueExpired()
                if is_disconnected is not None and await is_disconnected():
                    raise ClientDisconnected()
        except (asyncio.CancelledError, ClientDisconnected):
            # Cancels a still-queued job; a running one finishes and frees its slot itself.
            job.future.cancel()
            waiter.cancel()
            raise

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._stopped = True
            while True:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    self._admitted -= 1
                    if job.future.set_running_or_notify_cancel():
                        job.future.set_exception(ShuttingDown())
            self._queue.put(None)

    def _watch(self) -> None:
        poll = min(1.0, max(self._stall_seconds / 4, 0.01))
        while not self._stop_event.wait(poll):
            with self._lock:
                since = self._running_since
                age = self._clock() - since if since is not None else 0.0
                if since is None or age < self._stall_seconds:
                    continue
                self._stalled = f"inference stalled: running for {age:.0f}s (limit {self._stall_seconds:g}s)"
                message = self._stalled
            if self._on_stall is not None:
                self._on_stall(message)
            return

    def _admit(self, fn: Callable[[], Any]) -> _Job:
        with self._lock:
            if self._stopped:
                raise ShuttingDown()
            if self._admitted >= self._capacity:
                raise Overloaded()
            self._admitted += 1
            job = _Job(fn, self._clock())
            self._queue.put(job)
        return job

    def _release(self) -> None:
        with self._lock:
            self._admitted -= 1
            self._running_since = None

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            self._execute(job)

    def _execute(self, job: _Job) -> None:
        if not job.future.set_running_or_notify_cancel():
            self._release()
            return
        if self._clock() - job.enqueued > self._budget:
            self._release()
            job.future.set_exception(QueueExpired())
            return
        with self._lock:
            self._running_since = self._clock()
        try:
            result = job.fn()
        except BaseException as exc:  # delivered to the awaiting request, not swallowed
            self._release()
            job.future.set_exception(exc)
            return
        self._release()
        job.future.set_result(result)
