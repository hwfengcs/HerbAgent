"""智能体基类：统一 LLM 调用、工具调用与事件上报。"""
from __future__ import annotations

import json
import time

from ..llm import LLMClient
from ..tools.base import RunContext
from .state import Blackboard


class BaseAgent:
    name: str = "base"          # 内部标识
    label: str = "智能体"        # 中文名
    role: str = ""              # 职责一句话
    tools: list[str] = []       # 可调用的工具（用于架构展示）

    def __init__(self, llm: LLMClient):
        self.llm = llm

    # ------------------------------------------------------------------
    def run(self, bb: Blackboard, ctx: RunContext) -> None:  # pragma: no cover - 子类实现
        raise NotImplementedError

    def think(self, ctx: RunContext, text: str) -> None:
        """向前端推送一条“思考/进展”文字。"""
        ctx.emit("thought", self.name, text=text)

    def tool(self, ctx: RunContext, name: str, **kwargs) -> dict:
        return ctx.call_tool(name, self.name, **kwargs)

    def ask_json(self, ctx: RunContext, system: str, user: str | dict, mode: str = "fast",
                 max_tokens: int = 6000, purpose: str = "") -> dict:
        """调用 LLM 并解析 JSON；记录思考模式、耗时与 token 用量。"""
        if not isinstance(user, str):
            user = json.dumps(user, ensure_ascii=False)
        before = (ctx.usage.prompt_tokens, ctx.usage.completion_tokens, ctx.usage.reasoning_tokens)
        ctx.emit("llm_call", self.name, mode=mode, purpose=purpose)
        t = time.time()
        try:
            data = self.llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                      mode=mode, usage=ctx.usage, max_tokens=max_tokens)
            ok = True
        except Exception as e:  # LLM 异常时返回空结果，由各智能体走兜底逻辑
            data, ok = {"_error": str(e)}, False
        u = ctx.usage
        ctx.emit("llm_result", self.name, mode=mode, purpose=purpose, ok=ok, latency=round(time.time() - t, 2),
                 prompt_tokens=u.prompt_tokens - before[0], completion_tokens=u.completion_tokens - before[1],
                 reasoning_tokens=u.reasoning_tokens - before[2])
        return data if isinstance(data, dict) else {"items": data}
