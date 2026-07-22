"""Lightweight in-process metrics registry.

Tracks counters (uploads, indexed docs, errors, chat requests) and latency summaries
(embedding, retrieval, generation). Exposed via ``GET /api/metrics`` for the dashboard.
This is intentionally minimal — swap for Prometheus later without changing callers.
"""

from __future__ import annotations

from collections import defaultdict, deque
from threading import Lock
from typing import Any


class MetricsRegistry:
    def __init__(self, window: int = 200) -> None:
        self._counters: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._lock = Lock()  # ingestion observes from worker threads

    def incr(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def observe_ms(self, name: str, value_ms: float) -> None:
        with self._lock:
            self._latencies[name].append(value_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = {
                name: self._summary(list(samples))
                for name, samples in self._latencies.items()
                if samples
            }
            return {"counters": dict(self._counters), "latency_ms": latencies}

    @staticmethod
    def _summary(samples: list[float]) -> dict[str, float]:
        ordered = sorted(samples)
        n = len(ordered)
        return {
            "count": n,
            "avg": round(sum(ordered) / n, 2),
            "p50": round(ordered[int(n * 0.50)], 2),
            "p95": round(ordered[min(n - 1, int(n * 0.95))], 2),
            "max": round(ordered[-1], 2),
        }
