"""工具层基础设施。

- :class:`Tool`：一个可被智能体 / ReAct 基线调用的工具（含 JSON Schema，可直接用于 function calling）；
- :class:`RunContext`：一次问答运行的上下文——图谱视图、实体链接器、LLM 用量、事件流、实验开关。
  智能体通过 ``ctx.call_tool`` 调用工具，调用过程以事件形式实时推送给前端，并完整记录在 trace 中。
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from ..kg.graph import KGView, get_kg
from ..kg.linker import EntityLinker
from ..llm import Usage


@dataclass
class Tool:
    name: str
    category: str                 # kg | bio | literature
    description: str
    parameters: dict              # JSON Schema
    func: Callable[..., Any]      # func(ctx, **kwargs) -> dict
    label: str = ""               # 中文显示名（前端用）

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


TOOLS: dict[str, Tool] = {}


def register(name: str, category: str, label: str, description: str, parameters: dict):
    """装饰器：注册工具。"""
    def deco(fn):
        TOOLS[name] = Tool(name, category, description, parameters, fn, label)
        return fn
    return deco


def _summarize(obj: Any, limit: int = 600) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…"


@dataclass
class RunContext:
    """一次运行的共享上下文（黑板之外的“运行环境”）。"""

    view: KGView = field(default_factory=lambda: KGView(get_kg()))
    on_event: Callable[[dict], None] | None = None
    options: dict = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    trace: list[dict] = field(default_factory=list)
    t0: float = field(default_factory=time.time)

    def __post_init__(self):
        self.linker = EntityLinker(self.view)
        self.tool_stats: dict[str, int] = {}

    @property
    def kg(self):
        return self.view.kg

    def opt(self, key: str, default=None):
        return self.options.get(key, default)

    def emit(self, etype: str, agent: str | None = None, **data) -> dict:
        ev = {"type": etype, "agent": agent, "t": round(time.time() - self.t0, 3), **data}
        self.trace.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:  # 前端断开等情况不影响推理流程
                pass
        return ev

    def call_tool(self, name: str, agent: str | None = None, **kwargs) -> dict:
        tool = TOOLS[name]
        return self.track(name, agent, kwargs, lambda: tool.func(self, **kwargs))

    def track(self, name: str, agent: str | None, args: dict, fn: Callable[[], Any], summary: Any = None) -> Any:
        """执行 fn 并以“工具调用”事件记录（用于智能体内部直接调用的图谱计算）。"""
        tool = TOOLS.get(name)
        label, category = (tool.label, tool.category) if tool else (name, "kg")
        self.emit("tool_call", agent, tool=name, label=label, category=category, args=args)
        t = time.time()
        try:
            result = fn()
            ok = True
        except Exception as e:  # 工具失败不应中断整个推理流程
            result = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=2)}
            ok = False
        dt = round(time.time() - t, 3)
        self.tool_stats[name] = self.tool_stats.get(name, 0) + 1
        if summary is None:
            summary = result.get("summary", result) if isinstance(result, dict) else str(type(result).__name__)
        self.emit("tool_result", agent, tool=name, label=label, category=category, ok=ok, latency=dt,
                  summary=_summarize(summary))
        return result


def tool_schemas(names: list[str] | None = None) -> list[dict]:
    return [TOOLS[n].schema() for n in (names or TOOLS)]
