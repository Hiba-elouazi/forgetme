"""Cost accounting. Owner: Hiba (H4).

Compute is counted in forward-backward example passes: one training step on one
example counts 1; a forward-only pass (monitor checks, SCRUB teacher outputs,
evaluation inside the loop) counts 1/3, since a backward pass costs about two forwards.
Logistic regression reports FLOPs instead, because its cost is dominated by the Hessian.

Memory is the peak resident set (RSS; Windows: working set) DURING one measured job, not
over the process's life: the runner runs every job in one process, so a lifetime peak
would give every job after the heaviest one that job's memory (issue #7). `measure()`
samples the current RSS every 10 ms in a background thread; when the job sets a new
process-lifetime peak, that exact peak is used instead, so spikes shorter than the
sampling interval are only missed below an earlier job's peak. The RSS at entry is kept
too, so a row can show what the job itself added. tracemalloc is not used: it does not
see torch's CPU tensors and it slows the timed code. On macOS (not a CI platform) there is
no cheap current-RSS reading, and the lifetime peak is reported as before.
"""

from __future__ import annotations

import functools
import math
import os
import platform
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field


@dataclass
class CostRecord:
    passes: float = 0.0  # forward-backward-equivalent example passes
    flops: float = 0.0  # logistic regression only
    seconds: float = 0.0
    peak_rss_mb: float = 0.0  # peak RSS during the measured job(s)
    rss_start_mb: float = math.nan  # RSS at entry; NaN in records cached before issue #7
    breakdown: dict[str, float] = field(default_factory=dict)

    def add_train(self, n_examples: int, tag: str = "train") -> None:
        self._add(float(n_examples), tag)

    def add_forward(self, n_examples: int, tag: str = "forward") -> None:
        self._add(n_examples / 3.0, tag)

    def _add(self, amount: float, tag: str) -> None:
        self.passes += amount
        self.breakdown[tag] = self.breakdown.get(tag, 0.0) + amount

    def to_dict(self) -> dict:
        return asdict(self)


# Part of every cached unlearned model's spec: models whose cost was measured with the
# process-lifetime peak (before issue #7) are re-run instead of reused.
MEMORY_METHOD = "job-peak-sampled-v1"
SAMPLE_SECONDS = 0.01


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (monotonic over the process life)."""
    if sys.platform == "win32":
        return _memory_counters_windows().PeakWorkingSetSize / (1024 * 1024)
    import resource  # Unix only: importing it at module level breaks Windows

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def current_rss_mb() -> float:
    """Resident memory of this process now (macOS: the lifetime peak, see module docstring)."""
    if sys.platform == "win32":
        return _memory_counters_windows().WorkingSetSize / (1024 * 1024)
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="utf-8") as f:
            resident_pages = int(f.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    return peak_rss_mb()


@functools.lru_cache(maxsize=1)
def _psapi_windows():
    """psapi's GetProcessMemoryInfo and its counters struct, loaded once."""
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    return ctypes, kernel32, psapi, ProcessMemoryCounters


def _memory_counters_windows():
    """The process's PROCESS_MEMORY_COUNTERS (working set now and at its peak), via psapi."""
    ctypes, kernel32, psapi, ProcessMemoryCounters = _psapi_windows()
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                      counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return counters


class _PeakSampler:
    """Largest current RSS seen between start and stop, sampled in a daemon thread."""

    def __init__(self, interval: float = SAMPLE_SECONDS):
        self.interval = interval
        self.start_mb = current_rss_mb()
        self.lifetime_start_mb = peak_rss_mb()
        self.peak_mb = self.start_mb
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._done.wait(self.interval):
            self.peak_mb = max(self.peak_mb, current_rss_mb())

    def stop(self) -> float:
        self._done.set()
        self._thread.join()
        peak = max(self.peak_mb, current_rss_mb())
        lifetime = peak_rss_mb()
        if lifetime > self.lifetime_start_mb:  # the job set a new process peak: it is exact
            peak = max(peak, lifetime)
        return peak


@contextmanager
def measure(cost: CostRecord):
    sampler = _PeakSampler()
    start = time.perf_counter()
    try:
        yield cost
    finally:
        cost.seconds += time.perf_counter() - start
        cost.peak_rss_mb = max(cost.peak_rss_mb, sampler.stop())
        if math.isnan(cost.rss_start_mb):
            cost.rss_start_mb = sampler.start_mb


def environment() -> dict[str, str]:
    import torch

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "threads": str(torch.get_num_threads()),
    }
