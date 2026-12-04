"""ReAct 基线（Yao et al., 2023, ReAct: Synergizing Reasoning and Acting in Language Models）。

单个 LLM 智能体，使用与多智能体系统 **完全相同的工具集**（知识图谱 / 生物学 / 文献），
以“思考(Thought) → 行动(Action=工具调用) → 观察(Observation)”循环自主决定何时调用何种工具，
直到给出最终答案。用于对比“固定分工的多智能体协作”与“单智能体自主工具调用”两种架构。
"""
from __future__ import annotations

import json
import time
from typing import Callable

from ..kg.graph import KGView, get_kg
from ..llm import LLMClient, parse_json
from ..tools import TOOLS, RunContext, tool_schemas

SYSTEM = """你是中药作用机制解析助手，采用 ReAct（推理-行动）方式工作：
每一步先用一两句话写出你的思考（Thought），再调用一个工具（Action），根据工具返回（Observation）决定下一步。
任务：针对用户询问的药物（方剂/药材/成分），给出“药物-活性成分-靶点-疾病”四跳作用通路（最多 8 条，按可信度排序）
并给出可解释性说明。要求：
- 通路中的成分、靶点、疾病应来自知识图谱工具的返回结果，避免凭空编造；
- 可使用文献共现、富集分析、PPI 等工具核验证据；
- 若药物未被知识图谱收录，可依据专业知识推断其组成或成分，再用工具检索；
- 工具调用次数有限，请高效使用。
完成后不要再调用工具，直接输出最终答案（只输出 JSON）：
{"summary": "整体机制概述", "paths": [{"drug": "药物", "ingredient": "成分名", "target": "靶点基因符号",
"disease": "疾病名", "explanation": "该通路的解释"}]}"""

FINAL_NUDGE = "已达到工具调用上限。请基于已有信息立即输出最终答案 JSON（不要再调用工具）。"
REACT_TOOLS = [n for n in TOOLS]  # 与多智能体系统相同的全部工具


def _compact(obj, limit: int = 1800) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…(截断)"


class ReActAgent:
    def __init__(self, llm: LLMClient | None = None, max_steps: int = 10, mode: str = "standard"):
        self.llm = llm or LLMClient()
        self.max_steps = max_steps
        self.mode = mode

    def run(self, query: str, on_event: Callable[[dict], None] | None = None, view: KGView | None = None,
            options: dict | None = None) -> dict:
        ctx = RunContext(view=view or KGView(get_kg()), on_event=on_event, options=options or {})
        t0 = time.time()
        ctx.emit("run_start", None, query=query, system="react")
        messages: list = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
        tools = tool_schemas(REACT_TOOLS)
        final_text, steps = "", 0
        for steps in range(1, self.max_steps + 2):
            last = steps > self.max_steps
            if last:
                messages.append({"role": "user", "content": FINAL_NUDGE})
            ctx.emit("llm_call", "react", mode=self.mode, purpose=f"第{steps}步")
            msg = self.llm.chat(messages, mode=self.mode, usage=ctx.usage, tools=None if last else tools,
                                max_tokens=6000)
            messages.append(msg.model_dump(exclude_none=True))
            if msg.content:
                ctx.emit("thought", "react", text=msg.content[:400])
            if not msg.tool_calls:
                final_text = msg.content or ""
                break
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                name = call.function.name
                if name in TOOLS:
                    obs = ctx.call_tool(name, "react", **args)
                else:
                    obs = {"error": f"未知工具 {name}"}
                messages.append({"role": "tool", "tool_call_id": call.id, "content": _compact(obs)})
        try:
            ans = parse_json(final_text)
        except Exception:
            ans = {"summary": final_text[:500], "paths": []}
        paths = [p for p in ans.get("paths", []) if isinstance(p, dict)][:8]
        for i, p in enumerate(paths, 1):
            p["rank"] = i
        result = {"query": query, "system": "react", "answer": {"summary": ans.get("summary", ""), "paths": paths},
                  "steps": steps, "usage": ctx.usage.to_dict(), "tool_stats": ctx.tool_stats,
                  "latency_s": round(time.time() - t0, 2)}
        ctx.emit("final", None, result=result)
        result["trace"] = ctx.trace
        return result
