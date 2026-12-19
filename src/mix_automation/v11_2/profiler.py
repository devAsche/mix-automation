"""Wall-clock profiler for render stages (M0: measure where the minutes go before optimising)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageProfiler:
    """Collects (stage, seconds) pairs in execution order; nested stages are recorded separately."""

    records: list[tuple[str, float]] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.records.append((name, time.perf_counter() - t0))

    def summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, sec in self.records:
            out[name] = out.get(name, 0.0) + sec
        return out

    def table_lines(self) -> list[str]:
        total = sum(sec for _n, sec in self.records)
        lines = [f"{'stage':<28}{'s':>8}{'%':>7}"]
        for name, sec in sorted(self.summary().items(), key=lambda kv: -kv[1]):
            share = sec / total if total > 0.0 else 0.0
            lines.append(f"{name:<28}{sec:>8.2f}{share:>7.1%}")
        return lines
