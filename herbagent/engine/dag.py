"""Observable DAG stage runner with fault isolation and circuit breaking."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class StageTelemetry:
    """Timing and outcome telemetry for one agent stage execution."""

    agent: str
    method: str
    title: str
    latency_s: float
    status: str = "ok"  # ok | failed | skipped
    error: str | None = None

    def to_dict(self) -> dict:
        out = {
            "agent": self.agent,
            "method": self.method,
            "title": self.title,
            "latency_s": round(self.latency_s, 3),
            "status": self.status,
        }
        if self.error:
            out["error"] = self.error
        return out


@dataclass
class ExecutionReport:
    """Structured execution report across all DAG stages of a multi-agent run."""

    stages: list[StageTelemetry] = field(default_factory=list)

    @property
    def failed_stages(self) -> int:
        return sum(1 for s in self.stages if s.status == "failed")

    @property
    def total_stage_latency_s(self) -> float:
        return round(sum(s.latency_s for s in self.stages), 3)

    def record(self, telemetry: StageTelemetry) -> None:
        self.stages.append(telemetry)

    def to_dict(self) -> dict:
        return {
            "n_stages": len(self.stages),
            "failed_stages": self.failed_stages,
            "total_stage_latency_s": self.total_stage_latency_s,
            "stages": [s.to_dict() for s in self.stages],
        }


class CircuitBreaker:
    """Lightweight sliding-failure circuit breaker for external bioinformatics/LLM calls."""

    def __init__(self, failure_threshold: int = 5, reset_timeout_s: float = 60.0):
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if time.time() - self._opened_at >= self.reset_timeout_s:
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def call(self, fn: Callable, *args, **kwargs):
        if self.is_open:
            raise RuntimeError("CircuitBreaker is open due to consecutive upstream failures")
        try:
            res = fn(*args, **kwargs)
            self._failures = 0
            return res
        except Exception:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.time()
            raise
