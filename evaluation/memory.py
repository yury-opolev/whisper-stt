"""Per-process GPU memory peak, honestly scoped.

Whole-GPU `memory.used` includes other processes and is NOT a per-model peak, so it is
never used for the gate. The credible source is nvidia-smi's per-process compute-apps
list for this PID; where that reports N/A (for example under WSL or in a container that
cannot see the PID) the measurement is incomplete and the gate fails — there is no
fallback to a different metric.
"""
import subprocess
import threading


class PeakSampler:
    """Polls `read()` in the background while a run executes; also reads at start and stop."""

    def __init__(self, read, scope: str, source: str, interval: float = 0.05):
        self._read = read
        self._scope = scope
        self._source = source
        self._interval = interval
        self._readings: list = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def sample(self) -> None:
        value = self._read()
        with self._lock:
            self._readings.append(value)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self._thread = threading.Thread(target=self._loop, name="gpu-peak", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.sample()

    def result(self) -> dict:
        with self._lock:
            readings = list(self._readings)
        valid = [r for r in readings if r is not None]
        return {
            "scope": self._scope,
            "source": self._source,
            "peakMb": max(valid) if valid else None,
            "samples": len(readings),
            "complete": bool(valid) and len(valid) == len(readings),
        }


def parse_process_memory(output: str, pid: int):
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def process_memory_mb(pid: int):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_process_memory(out, pid)


def process_sampler(pid: int) -> PeakSampler:
    return PeakSampler(lambda: process_memory_mb(pid), "process", "nvidia-smi --query-compute-apps")