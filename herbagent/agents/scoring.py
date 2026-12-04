"""多智能体打分配置与通用打分函数。

权重默认值为人工先验；``scripts/07_train_ranker.py`` 在训练集/验证集上校准后写入
data/resources/agent_weights.json，运行时自动覆盖默认值。
"""
from __future__ import annotations

import json
import math

from ..config import EVIDENCE_LABEL, RESOURCES_DIR

DEFAULT_AGENT_WEIGHTS = {
    "prior_ing": 0.6,        # 生成智能体：LLM 选中的特征成分加分
    "prior_dis": 0.4,        # 生成智能体：符合药物功效方向的疾病系统加分
    "lit_it": 0.8,           # 文献：成分-靶点共现
    "lit_ty": 0.8,           # 文献：靶点-疾病共现
    "bio_kegg": 0.2,         # 生物学：靶点位于显著富集通路
    "bio_hub": 0.3,          # 生物学：PPI 网络核心度
    "verdict_keep": 0.2,
    "verdict_revise": -0.4,
    "llm_blend": 0.35,       # 最终排名中 LLM 锦标赛排名的占比
    "n_hypotheses": 30,      # 生成的候选假设数
    "n_review": 14,          # 进入反思核验的数量
    "n_final": 8,            # 最终输出的通路数
    "div_ing": 2,            # 最终输出中同一成分 / 靶点 / 疾病的最大出现次数（多样性约束）
    "div_tgt": 1,
    "div_dis": 2,
}


def load_agent_weights(ctx=None) -> dict:
    """默认值 ← 训练校准结果（agent_weights.json） ← 本次运行的 options["weights"]（调参 / 消融用）。"""
    w = dict(DEFAULT_AGENT_WEIGHTS)
    path = RESOURCES_DIR / "agent_weights.json"
    if path.exists():
        w.update(json.loads(path.read_text(encoding="utf-8")))
    if ctx is not None:
        w.update(ctx.opt("weights", {}) or {})
    return w


def lit_score(hits: int | None) -> float:
    """文献共现数 → [0,1]（对数压缩，100 篇以上记满分）。"""
    if not hits:
        return 0.0
    return min(math.log1p(hits) / math.log1p(100), 1.0)


def evidence_chain(ev: dict) -> str:
    return f"{ev.get('herb_ingredient', 'E1')}→{ev.get('ingredient_target', 'E4')}→{ev.get('target_disease', 'E1')}"


def template_explanation(h) -> str:
    """不依赖 LLM 的可解释性说明模板（KG 基线与 LLM 失败时的兜底）。"""
    ev, sp = h.evidence, h.support
    src = {"TCMSP_original": "TCMSP", "Open Targets": "Open Targets", "UniProt": "UniProt"}.get(ev.get("td_source"), ev.get("td_source"))
    via = f"（经{h.via_herb}）" if h.via_herb and h.via_herb != h.drug else ""
    lit1 = f"，文献共现 {sp['lit_it']} 篇" if sp.get("lit_it") else ""
    lit2 = f"，文献共现 {sp['lit_ty']} 篇" if sp.get("lit_ty") else ""
    return (f"{h.drug}{via}所含活性成分{h.ingredient['name']}（{EVIDENCE_LABEL['E1']}，E1）经 TCMSP 预测作用于靶点"
            f"{h.target['symbol']}（{h.target.get('cn', '')}，E4{lit1}）；{h.target['symbol']}与{h.disease['name']}存在关联"
            f"（{src}，{ev.get('target_disease')}{lit2}），提示{h.drug}可能通过{h.ingredient['name']}调控"
            f"{h.target['symbol']}参与{h.disease['name']}的防治。")
