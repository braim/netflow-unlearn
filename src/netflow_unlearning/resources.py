"""Wall-clock, CPU RSS, and accelerator peak-memory measurement."""

from __future__ import annotations

import os
import platform
import threading
import time
from dataclasses import dataclass

import torch

from .training import synchronize



def _rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except ImportError:
        pass
    try:
        import resource  # POSIX only; absent on Windows
    except ImportError:
        return 0
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux and most BSDs report KiB.
    return int(usage if platform.system() == "Darwin" else usage * 1024)


@dataclass
class ResourceUsage:
    elapsed_seconds: float
    rss_start_bytes: int
    rss_peak_bytes: int
    rss_peak_increment_bytes: int
    accelerator_start_bytes: int | None
    accelerator_peak_bytes: int | None
    accelerator_peak_increment_bytes: int | None
    accelerator_memory_status: str


class ResourceMonitor:
    """Sample process RSS while an operation executes.

    The reported RSS increment is relative to memory already held at entry, so
    model/data allocations common to unlearning and retraining are not charged
    twice.  CUDA peak allocation is reset at entry.  MPS currently lacks an
    equivalent reliable peak counter: unavailable values are None, never zero.
    CPU accelerator memory is not applicable; CUDA values are measured.
    """

    def __init__(self, device: torch.device, sample_interval: float = 0.02) -> None:
        self.device = device
        self.sample_interval = sample_interval
        self.result: ResourceUsage | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_rss = 0
        self._peak_rss = 0
        self._started = 0.0
        self._accelerator_start: int | None = None

    def _sample(self) -> None:
        while not self._stop.wait(self.sample_interval):
            self._peak_rss = max(self._peak_rss, _rss_bytes())

    def __enter__(self) -> ResourceMonitor:
        synchronize(self.device)
        self._accelerator_start = None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            self._accelerator_start = int(torch.cuda.memory_allocated(self.device))
        self._start_rss = _rss_bytes()
        self._peak_rss = self._start_rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        synchronize(self.device)
        elapsed = time.perf_counter() - self._started
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval * 5))
        self._peak_rss = max(self._peak_rss, _rss_bytes())
        accelerator: int | None = None
        memory_status = "not_applicable" if self.device.type == "cpu" else "unavailable"
        if self.device.type == "cuda":
            accelerator = int(torch.cuda.max_memory_allocated(self.device))
            memory_status = "measured"
        self.result = ResourceUsage(
            elapsed_seconds=elapsed,
            rss_start_bytes=self._start_rss,
            rss_peak_bytes=self._peak_rss,
            rss_peak_increment_bytes=max(0, self._peak_rss - self._start_rss),
            accelerator_start_bytes=self._accelerator_start,
            accelerator_peak_bytes=accelerator,
            accelerator_peak_increment_bytes=(
                max(0, accelerator - self._accelerator_start)
                if accelerator is not None and self._accelerator_start is not None
                else None
            ),
            accelerator_memory_status=memory_status,
        )
