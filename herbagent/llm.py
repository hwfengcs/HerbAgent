"""Multi-provider OpenAI-compatible LLM client for HerbAgent.

Key capabilities
----------------
1. **Adaptive Reasoning-Effort Routing** (``fast`` / ``standard`` / ``slow``):
   - ``fast``: low-latency deterministic steps (parsing, priors, reranking, synthesis);
   - ``standard``: light reasoning for routine review & evidence checking;
   - ``slow``: deep reasoning for unseen-drug generalization & complex inference.
   Automatically adapts thinking parameters for DeepSeek/reasoning endpoints while
   staying seamlessly compatible with OpenAI, Qwen, OpenRouter, vLLM, and Ollama.
2. ``chat_json``: structured JSON extraction with fenced-block stripping and automatic retry.
3. ``chat``: native OpenAI function calling (used by the ReAct baseline).
4. Thread-safe token/cost telemetry (:class:`Usage`) and optional SQLite response cache.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from . import config

THINKING_MODES = {
    "fast": {"extra_body": {"thinking": {"type": "disabled"}}},
    "standard": {"extra_body": {"thinking": {"type": "enabled"}}, "reasoning_effort": "low"},
    "slow": {"extra_body": {"thinking": {"type": "enabled"}}, "reasoning_effort": "high"},
}

# Reference token pricing (USD / 1M tokens) for upper-bound cost estimation
PRICE = {"input_hit": 0.006, "input_miss": 0.30, "output": 1.20}


@dataclass
class Usage:
    """Thread-safe cumulative LLM token and latency telemetry for a single run."""

    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    latency: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, u: Any, latency: float) -> None:
        if u is None:
            return
        details = getattr(u, "completion_tokens_details", None)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += u.prompt_tokens or 0
            self.cached_tokens += getattr(u, "prompt_cache_hit_tokens", 0) or 0
            self.completion_tokens += u.completion_tokens or 0
            self.reasoning_tokens += (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
            self.latency += latency

    @property
    def cost_usd(self) -> float:
        miss = self.prompt_tokens - self.cached_tokens
        return (
            self.cached_tokens * PRICE["input_hit"]
            + miss * PRICE["input_miss"]
            + self.completion_tokens * PRICE["output"]
        ) / 1e6

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "llm_latency_s": round(self.latency, 2),
            "cost_usd": round(self.cost_usd, 5),
        }


class _Cache:
    """Content-addressed SQLite response cache for reproducible experiments."""

    def __init__(self, path: Path):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT v FROM llm WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: dict) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO llm VALUES (?,?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )
            self.conn.commit()


def parse_json(text: str) -> Any:
    """Parse JSON from model output, tolerating markdown fences and surrounding prose."""
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        end = max(text.rfind("}"), text.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _supports_thinking(base_url: str, model: str, override: str) -> bool:
    if override == "true":
        return True
    if override == "false":
        return False
    low = f"{base_url} {model}".lower()
    return "deepseek" in low and ("flash" in low or "reasoner" in low or "v4" in low or "r1" in low)


class LLMClient:
    """OpenAI-compatible LLM client supporting DeepSeek, OpenAI, Qwen, OpenRouter, vLLM, and Ollama."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_path: Path | None = None,
        max_retries: int = 4,
    ):
        resolved_key = api_key or config.LLM_API_KEY
        resolved_url = base_url or config.LLM_BASE_URL
        if not resolved_key and "localhost" not in resolved_url and "127.0.0.1" not in resolved_url:
            raise RuntimeError(
                "LLM API key not configured. Set LLM_API_KEY (or DEEPSEEK_API_KEY / OPENAI_API_KEY) in .env"
            )
        self.model = model or config.LLM_MODEL
        self.base_url = resolved_url
        self.use_thinking = _supports_thinking(resolved_url, self.model, config.LLM_THINKING_SUPPORT)
        self.client = OpenAI(api_key=resolved_key or "local-no-key", base_url=resolved_url, timeout=180)
        self.max_retries = max_retries
        self.cache = _Cache(cache_path) if cache_path else None

    # ------------------------------------------------------------------
    def _mode_params(self, mode: str) -> dict[str, Any]:
        if not self.use_thinking:
            return {}
        return dict(THINKING_MODES.get(mode, {}))

    def _create(self, messages: list[dict], mode: str, usage: Usage | None, **kw) -> Any:
        mode_kw = self._mode_params(mode)
        params: dict[str, Any] = dict(model=self.model, messages=messages, **mode_kw)
        params.update(kw)
        if "extra_body" in kw and "extra_body" in mode_kw:
            params["extra_body"] = {**mode_kw["extra_body"], **kw["extra_body"]}
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**params)
                if usage is not None:
                    usage.add(resp.usage, time.time() - t0)
                return resp
            except Exception:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2

    def chat(
        self,
        messages: list[dict],
        mode: str = "fast",
        usage: Usage | None = None,
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> Any:
        """Return the raw message object (content / reasoning_content / tool_calls)."""
        kw: dict[str, Any] = {"max_tokens": max_tokens}
        if tools:
            kw["tools"] = tools
        if temperature is not None and (mode == "fast" or not self.use_thinking):
            kw["temperature"] = temperature
        return self._create(messages, mode, usage, **kw).choices[0].message

    def chat_text(
        self,
        messages: list[dict],
        mode: str = "fast",
        usage: Usage | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> str:
        return self.chat(messages, mode, usage, max_tokens=max_tokens, temperature=temperature).content or ""

    def chat_json(
        self,
        messages: list[dict],
        mode: str = "fast",
        usage: Usage | None = None,
        max_tokens: int = 6000,
        temperature: float | None = None,
        retries: int = 2,
    ) -> Any:
        """Request structured JSON output and parse it, retrying on syntax errors."""
        key = None
        if self.cache is not None:
            key = hashlib.sha256(
                json.dumps([self.model, mode, messages], ensure_ascii=False).encode()
            ).hexdigest()
            hit = self.cache.get(key)
            if hit is not None:
                return hit["data"]
        msgs = list(messages)
        last_err: Exception | None = None
        for _ in range(retries + 1):
            kw: dict[str, Any] = {"max_tokens": max_tokens}
            if mode == "fast" or not self.use_thinking:
                kw["response_format"] = {"type": "json_object"}
                if temperature is not None:
                    kw["temperature"] = temperature
            resp = self._create(msgs, mode, usage, **kw)
            text = resp.choices[0].message.content or ""
            try:
                data = parse_json(text)
                if self.cache is not None and key:
                    self.cache.set(key, {"data": data})
                return data
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
                msgs = list(messages) + [
                    {"role": "assistant", "content": text[:2000]},
                    {"role": "user", "content": "The previous output was not valid JSON. Return a single valid JSON object only."},
                ]
        raise ValueError(f"LLM failed to return valid JSON: {last_err}")
