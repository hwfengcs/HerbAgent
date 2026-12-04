"""纯 LLM 基线：不调用任何工具，仅凭模型参数化知识回答四跳通路。用于衡量“幻觉”与工具增强的收益。"""
from __future__ import annotations

import time

from ..llm import LLMClient, Usage

SYSTEM = """你是中药药理学专家。请仅凭你的专业知识，回答用户询问药物（方剂/药材/成分）的作用机制，
给出“药物-活性成分-靶点-疾病”四跳通路（8 条，按可信度排序；靶点用人类基因符号，成分给中文名），并解释。
只输出 JSON：{"summary": "整体机制概述", "paths": [{"drug": "药物", "ingredient": "成分", "target": "基因符号",
"disease": "疾病", "explanation": "解释"}]}"""


class LLMOnly:
    def __init__(self, llm: LLMClient | None = None, mode: str = "standard"):
        self.llm = llm or LLMClient()
        self.mode = mode

    def run(self, query: str, **_) -> dict:
        usage, t0 = Usage(), time.time()
        try:
            ans = self.llm.chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}],
                                     mode=self.mode, usage=usage, max_tokens=8000)
        except Exception as e:
            ans = {"summary": f"ERROR {e}", "paths": []}
        paths = [p for p in ans.get("paths", []) if isinstance(p, dict)][:8]
        for i, p in enumerate(paths, 1):
            p["rank"] = i
        return {"query": query, "system": "llm_only", "answer": {"summary": ans.get("summary", ""), "paths": paths},
                "usage": usage.to_dict(), "latency_s": round(time.time() - t0, 2)}
