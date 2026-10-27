"""Cost accounting. Owner: Hiba (H4).

Compute is counted in forward-backward example passes: one training step on one
example counts 1; a forward-only pass (monitor checks, SCRUB teacher outputs,
evaluation inside the loop) counts 1/3, since a backward pass costs about two forwards.
Logistic regression reports FLOPs instead, because its cost is dominated by the Hessian.
"""

from __future__ import annotations

import platform
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field


@dataclass
class CostRecord:
    passes: float = 0.0  # forward-backward-equivalent example passes
    flops: float = 0.0  # logistic regression only
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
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


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (monotonic over the process life).

    Compare runs only when each runs in a fresh process, as the runner does per job
    when measuring memory for the report.
    """
    if sys.platform == "win32":
        return _peak_working_set_mb_windows()
    import resource  # Unix only: importing it at module level breaks Windows

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def _peak_working_set_mb_windows() -> float:
    """Windows equivalent of ru_maxrss: the process's peak working set, via psapi."""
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

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                      counters.cb):
        return float("nan")
    return counters.PeakWorkingSetSize / (1024 * 1024)


@contextmanager
def measure(cost: CostRecord):
    start = time.perf_counter()
    try:
        yield cost
    finally:
        cost.seconds += time.perf_counter() - start
        cost.peak_rss_mb = max(cost.peak_rss_mb, peak_rss_mb())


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
