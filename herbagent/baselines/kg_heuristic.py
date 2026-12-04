"""纯知识图谱启发式基线：不使用 LLM。

实体链接 → 图谱四跳通路枚举 → 校准后的拓扑/证据打分 → 多样性筛选前 8 条 → 模板化解释。
药物未被图谱收录时无法作答（用于体现泛化能力的差异）。
"""
from __future__ import annotations

import re
import time

from ..agents.generation import make_hypothesis
from ..agents.scoring import template_explanation
from ..kg.graph import KGView, get_kg
from ..tools import RunContext
from ..tools.kg_tools import drug_herb_weights, ranked_candidates, resolve_drug, select_diverse

_Q = re.compile(r"(的|是|有|如何|怎样|怎么|请|解析|分析|作用|机制|机理|通路|什么|哪些|？|\?|。|，|,|从|网络药理学|角度)")


class KGHeuristic:
    def run(self, query: str, view: KGView | None = None, drug: str | None = None, **_) -> dict:
        t0 = time.time()
        ctx = RunContext(view=view or KGView(get_kg()))
        name = drug or _Q.split(query)[0].strip()
        d = resolve_drug(ctx, name) or next((resolve_drug(ctx, w) for w in _Q.split(query) if w and resolve_drug(ctx, w)), None)
        paths, ranked = [], []
        if d:
            hw, extra = drug_herb_weights(ctx, d)
            cands = ranked_candidates(ctx, hw, extra)
            if not cands.empty:
                top = select_diverse(cands, 8)
                for i, r in enumerate(top.itertuples(), 1):
                    h = make_hypothesis(ctx, r, d["name"], f"H{i}")
                    paths.append({"rank": i, "drug": h.drug, "via_herb": h.via_herb, "ingredient": h.ingredient,
                                  "target": h.target, "disease": h.disease, "evidence": h.evidence,
                                  "explanation": template_explanation(h)})
                ranked = [{"mol_id": r.mol_id, "target_id": int(r.target_id), "disease_id": int(r.disease_id)}
                          for r in cands.head(100).itertuples()]
        return {"query": query, "system": "kg_heuristic", "drug": d,
                "answer": {"summary": "" if d else "知识图谱未收录该药物，无法作答。", "paths": paths},
                "ranked_all": ranked, "usage": {"calls": 0, "cost_usd": 0.0}, "latency_s": round(time.time() - t0, 3)}
