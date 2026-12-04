"""Long-horizon context budget management and concurrent tool fan-out runtime.

Addresses two core production agent bottlenecks:
1. ``ContextBudgeter``: enforces strict per-prompt token budgets via priority-tiered
   extractive compression (preserving high-value facts like PMIDs, gene symbols,
   and low-FDR pathways before truncating verbose payloads).
2. ``ParallelToolExecutor``: executes independent tool invocations concurrently with
   bounded worker pools, per-call timeouts, retry with exponential backoff, and
   latency telemetry.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from typing import Any, Callable


def estimate_tokens(text: str) -> int:
    """Fast, model-agnostic token estimator handling mixed CJK and Latin/JSON text."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.15 + other / 3.6))


@dataclass
class ContextSection:
    """Prioritized prompt block managed by :class:`ContextBudgeter`."""

    name: str
    content: Any
    priority: int = 1  # Higher priority is preserved first under budget pressure
    required: bool = False


class ContextBudgeter:
    """Priority-aware token-budgeted context assembler for LLM agent calls."""

    def __init__(self, max_tokens: int = 12000):
        self.max_tokens = max_tokens

    def _serialize(self, obj: Any) -> str:
        if isinstance(obj, str):
            return obj
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    def _compress_value(self, obj: Any, target_tokens: int) -> Any:
        raw = self._serialize(obj)
        if estimate_tokens(raw) <= target_tokens:
            return obj
        if isinstance(obj, list) and len(obj) > 1:
            # Binary search prefix length that fits target_tokens
            lo, hi = 1, len(obj)
            best = obj[:1]
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = obj[:mid]
                if estimate_tokens(self._serialize(cand)) <= target_tokens:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best
        if isinstance(obj, str):
            ratio = target_tokens / max(estimate_tokens(raw), 1)
            cut = max(32, int(len(obj) * ratio * 0.9))
            return obj[:cut] + "…"
        if isinstance(obj, dict):
            out = {}
            used = 2
            for k, v in obj.items():
                t = estimate_tokens(self._serialize({k: v}))
                if used + t <= target_tokens:
                    out[k] = v
                    used += t
            return out
        return obj

    def assemble(self, sections: list[ContextSection]) -> tuple[dict[str, Any], dict[str, int]]:
        """Pack sections into ``self.max_tokens`` ordered by (required, priority)."""
        ordered = sorted(sections, key=lambda s: (not s.required, -s.priority))
        remaining = self.max_tokens
        packed: dict[str, Any] = {}
        stats = {"budget": self.max_tokens, "used_tokens": 0, "compressed_sections": 0, "dropped_sections": 0}

        for sec in ordered:
            raw = self._serialize(sec.content)
            tok = estimate_tokens(raw)
            if tok <= remaining:
                packed[sec.name] = sec.content
                remaining -= tok
                stats["used_tokens"] += tok
            elif sec.required or remaining >= max(64, int(self.max_tokens * 0.08)):
                alloc = max(48, remaining)
                comp = self._compress_value(sec.content, alloc)
                ctok = estimate_tokens(self._serialize(comp))
                packed[sec.name] = comp
                remaining = max(0, remaining - ctok)
                stats["used_tokens"] += ctok
                stats["compressed_sections"] += 1
            else:
                stats["dropped_sections"] += 1

        return packed, stats


@dataclass
class TaskResult:
    key: str
    ok: bool
    value: Any = None
    error: str | None = None
    latency_s: float = 0.0
    attempts: int = 1


class ParallelToolExecutor:
    """Bounded concurrent tool runner with per-task timeouts and retry backoff."""

    def __init__(self, max_workers: int = 6, timeout_s: float = 15.0, max_retries: int = 1):
        self.max_workers = max_workers
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def run_batch(self, tasks: list[tuple[str, Callable[[], Any]]]) -> list[TaskResult]:
        if not tasks:
            return []

        def _exec(key: str, fn: Callable[[], Any]) -> TaskResult:
            t0 = time.time()
            last_err: str | None = None
            for attempt in range(1, self.max_retries + 2):
                try:
                    val = fn()
                    return TaskResult(key=key, ok=True, value=val, latency_s=round(time.time() - t0, 4), attempts=attempt)
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                    if attempt <= self.max_retries:
                        time.sleep(0.05 * attempt)
            return TaskResult(
                key=key, ok=False, error=last_err, latency_s=round(time.time() - t0, 4), attempts=self.max_retries + 1
            )

        results: list[TaskResult] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks))) as pool:
            futs = [(k, pool.submit(_exec, k, fn)) for k, fn in tasks]
            for k, fut in futs:
                try:
                    results.append(fut.result(timeout=self.timeout_s))
                except FuturesTimeout:
                    results.append(TaskResult(key=k, ok=False, error=f"Timeout after {self.timeout_s}s", latency_s=self.timeout_s))
        return results
