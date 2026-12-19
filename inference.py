"""Single-worker, bounded-admission scheduler for blocking inference.

Torch-free so CI covers it with fake engines. Exactly one daemon worker thread runs
jobs one at a time (one model, one GPU). At most `1 running + max_waiting waiting`
jobs are admitted; the rest are rejected immediately (`Overloaded` -> HTTP 429).

A job's admission slot is released only when the worker finishes (or skips) it, never
when the client cancels: a cancelled running job still occupies the GPU. Queued jobs
that were cancelled, whose client disconnected, or that waited past the queue budget
are skipped without touching the model. The worker is a daemon thread and shutdown
never joins it, so a wedged inference cannot block process shutdown.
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
    ):
        self._capacity = 1 + max_waiting
        self._budget = queue_budget_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._admitted = 0
        self._running_since: float | None = None
        self._stopped = False
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="inference-worker", daemon=True)
        self._worker.start()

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
            try:
                self._execute(job)
            finally:
                self._release()

    def _execute(self, job: _Job) -> None:
        if not job.future.set_running_or_notify_cancel():
            return
        if self._clock() - job.enqueued > self._budget:
            job.future.set_exception(QueueExpired())
            return
        with self._lock:
            self._running_since = self._clock()
        try:
            job.future.set_result(job.fn())
        except BaseException as exc:  # delivered to the awaiting request, not swallowed
            job.future.set_exception(exc)
