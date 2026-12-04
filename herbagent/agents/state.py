"""多智能体共享状态（黑板）。

所有智能体读写同一个 :class:`Blackboard`；每条候选通路是一个 :class:`Hypothesis`，
在“生成 → 排序 → 反思 → 演化 → 元评审”的过程中不断被打分、批注、修订。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Hypothesis:
    hid: str
    drug: str
    via_herb: str | None
    ingredient: dict          # {id, name, en}
    target: dict              # {id, symbol, name, cn}
    disease: dict             # {id, name, en, system}
    evidence: dict            # 各跳证据等级与来源
    features: dict            # 图谱拓扑特征
    kg_score: float
    origin: str = "kg_search"            # kg_search | generalization | evolution
    scores: dict = field(default_factory=dict)       # kg / prior / literature / bio / llm / final
    support: dict = field(default_factory=dict)      # 文献、富集、PPI 等验证结果
    critique: str = ""
    verdict: str = "pending"             # pending | keep | revise | reject
    history: list = field(default_factory=list)
    explanation: str = ""

    @property
    def key(self) -> tuple:
        return (self.ingredient["id"], int(self.target["id"]), int(self.disease["id"]))

    def label(self) -> str:
        return f"{self.drug}→{self.ingredient['name']}→{self.target['symbol']}→{self.disease['name']}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Blackboard:
    query: str
    plan: dict = field(default_factory=dict)
    drug: dict = field(default_factory=dict)          # {name, type, id, seen, components[]}
    thinking_mode: str = "standard"
    herb_weights: dict = field(default_factory=dict)  # {herb_id: w}
    inferred_ingredients: dict = field(default_factory=dict)   # 泛化推断出的成分 {mol_id: 置信度}
    generalization: dict = field(default_factory=dict)         # 相似度智能体的推断记录
    prior: dict = field(default_factory=dict)          # 生成智能体的知识先验（特征成分、疾病方向）
    candidates: pd.DataFrame | None = None             # 全部候选通路（内部）
    hypotheses: list[Hypothesis] = field(default_factory=list)
    clusters: list = field(default_factory=list)
    bio: dict = field(default_factory=dict)            # 富集 / PPI 结果
    synergy: dict = field(default_factory=dict)        # 多成分网络协同拓扑画像（PPR & MCSI）
    reviews: list = field(default_factory=list)        # 反思记录
    evolution_log: list = field(default_factory=list)
    memory_hits: list = field(default_factory=list)
    final: dict = field(default_factory=dict)
    ranked_all: list = field(default_factory=list)     # 完整排序列表（用于评测 Recall@50）
    notes: list = field(default_factory=list)
    hid_seq: int = 0                                   # 假设编号器（单调递增，避免去重/演化后编号冲突）

    def new_hid(self) -> str:
        self.hid_seq += 1
        return f"H{self.hid_seq}"

    def get(self, hid: str) -> Hypothesis | None:
        return next((h for h in self.hypotheses if h.hid == hid), None)

    def top(self, k: int) -> list[Hypothesis]:
        return sorted(self.hypotheses, key=lambda h: -h.scores.get("final", h.kg_score))[:k]

    def snapshot(self, k: int = 12) -> list[dict]:
        """给前端的精简快照。"""
        out = []
        live = [h for h in self.hypotheses if h.verdict not in ("reject", "superseded")]
        for h in sorted(live, key=lambda h: -h.scores.get("final", h.kg_score))[:k]:
            out.append({"hid": h.hid, "ingredient": h.ingredient["name"], "target": h.target["symbol"],
                        "disease": h.disease["name"], "via_herb": h.via_herb, "origin": h.origin,
                        "score": round(h.scores.get("final", h.kg_score), 3), "verdict": h.verdict})
        return out


def to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x
