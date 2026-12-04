"""Thread-safe Prometheus-compatible runtime observability metrics."""
from __future__ import annotations

import threading
import time


class MetricsRegistry:
    """Zero-dependency thread-safe metrics collector exporting Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.http_requests: dict[tuple[str, str, int], int] = {}
        self.runs_total: dict[str, int] = {"mas": 0, "react": 0}
        self.runs_errors: dict[str, int] = {"mas": 0, "react": 0}
        self.run_latency_sum: dict[str, float] = {"mas": 0.0, "react": 0.0}
        self.active_runs = 0

    def inc_http(self, method: str, path: str, status: int) -> None:
        with self._lock:
            key = (method, path, status)
            self.http_requests[key] = self.http_requests.get(key, 0) + 1

    def start_run(self) -> None:
        with self._lock:
            self.active_runs += 1

    def finish_run(self, engine: str, latency_s: float, error: bool = False) -> None:
        eng = engine if engine in self.runs_total else "mas"
        with self._lock:
            self.active_runs = max(0, self.active_runs - 1)
            self.runs_total[eng] += 1
            self.run_latency_sum[eng] += max(0.0, latency_s)
            if error:
                self.runs_errors[eng] += 1

    def render_prometheus(self, kg_stats: dict | None = None) -> str:
        lines = [
            "# HELP herbagent_uptime_seconds Process uptime in seconds",
            "# TYPE herbagent_uptime_seconds gauge",
            f"herbagent_uptime_seconds {time.time() - self.started_at:.2f}",
            "# HELP herbagent_active_runs Currently executing multi-agent runs",
            "# TYPE herbagent_active_runs gauge",
            f"herbagent_active_runs {self.active_runs}",
            "# HELP herbagent_runs_total Total analysis runs by engine",
            "# TYPE herbagent_runs_total counter",
        ]
        with self._lock:
            for eng, cnt in self.runs_total.items():
                lines.append(f'herbagent_runs_total{{engine="{eng}"}} {cnt}')
            lines.append("# HELP herbagent_runs_errors_total Failed analysis runs by engine")
            lines.append("# TYPE herbagent_runs_errors_total counter")
            for eng, cnt in self.runs_errors.items():
                lines.append(f'herbagent_runs_errors_total{{engine="{eng}"}} {cnt}')
            lines.append("# HELP herbagent_run_duration_seconds_sum Cumulative run duration in seconds")
            lines.append("# TYPE herbagent_run_duration_seconds_sum counter")
            for eng, total in self.run_latency_sum.items():
                lines.append(f'herbagent_run_duration_seconds_sum{{engine="{eng}"}} {total:.3f}')
            if self.http_requests:
                lines.append("# HELP herbagent_http_requests_total HTTP requests by method, path and status")
                lines.append("# TYPE herbagent_http_requests_total counter")
                for (method, path, status), cnt in sorted(self.http_requests.items()):
                    lines.append(
                        f'herbagent_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {cnt}'
                    )
        if kg_stats:
            lines.append("# HELP herbagent_kg_entities Knowledge graph entity counts")
            lines.append("# TYPE herbagent_kg_entities gauge")
            for k in ("herbs", "formulas", "ingredients", "targets", "diseases"):
                if k in kg_stats:
                    lines.append(f'herbagent_kg_entities{{type="{k}"}} {kg_stats[k]}')
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
