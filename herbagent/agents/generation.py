"""生成智能体：知识图谱束搜索生成候选四跳通路，并融合 LLM 的药理知识先验。

搜索过程（选择-扩展-评估-回溯）：
- 选择：从药物（单味药 / 方剂各组成药按君臣佐使加权 / 泛化推断的成分）出发；
- 扩展：药材 → 活性成分 → 人源靶点 → 常见疾病，逐跳展开；
- 评估：按网络拓扑与证据等级的校准打分（权重由训练集学习）；
- 回溯：无法延伸到疾病的成分 / 靶点分支被剪除（记录为回溯数）。
随后 LLM 从候选成分中挑选特征性活性成分、判断疾病方向，作为先验加分，最后做多样性筛选得到候选假设池。
"""
from __future__ import annotations

import pandas as pd

from ..algorithms.network_synergy import compute_drug_synergy
from ..tools.base import RunContext
from ..tools.kg_tools import path_record, ranked_candidates, select_diverse
from . import prompts
from .base import BaseAgent
from .scoring import load_agent_weights
from .state import Blackboard, Hypothesis


def make_hypothesis(ctx: RunContext, row, drug_name: str, hid: str, origin: str = "kg_search") -> Hypothesis:
    rec = path_record(ctx, row, drug_name)
    h = Hypothesis(hid=hid, drug=drug_name, via_herb=rec["via_herb"], ingredient=rec["ingredient"],
                   target=rec["target"], disease=rec["disease"], evidence=rec["evidence"],
                   features=rec["features"], kg_score=rec["kg_score"], origin=origin)
    h.scores = {"kg": rec["kg_score"], "gen": float(getattr(row, "gen_score", rec["kg_score"]))}
    h.scores["final"] = h.scores["gen"]
    h.features["prior_ing"] = float(getattr(row, "f_prior_ing", 0.0))
    h.features["prior_dis"] = float(getattr(row, "f_prior_dis", 0.0))
    return h


class GenerationAgent(BaseAgent):
    name = "generation"
    label = "生成智能体"
    role = "基于知识图谱束搜索（选择-扩展-评估-回溯）生成候选四跳通路，融合 LLM 药理知识先验"
    tools = ["find_mechanism_paths", "get_herb_ingredients"]

    def run(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        kg = ctx.kg
        drug_name = bb.drug.get("name") or bb.drug.get("mention")
        args = {"herbs": [kg.herbs[h]["cn"] for h in bb.herb_weights],
                "inferred_ingredients": len(bb.inferred_ingredients), "disease": bb.plan.get("disease_name")}
        cands = ctx.track("find_mechanism_paths", self.name, args,
                          lambda: ranked_candidates(ctx, bb.herb_weights, bb.inferred_ingredients, bb.plan.get("disease_id")),
                          summary="图谱束搜索")
        if not isinstance(cands, pd.DataFrame) or cands.empty:
            bb.candidates = pd.DataFrame()
            self.think(ctx, "知识图谱中未能找到可延伸到疾病的通路")
            return

        expanded = set().union(*(ctx.view.herb_ingredients(h) for h in bb.herb_weights)) if bb.herb_weights else set()
        expanded |= set(bb.inferred_ingredients)
        active = {m for m in expanded if not kg.ingredients[m]["nonspecific"]}
        self.think(ctx, f"束搜索：展开活性成分 {len(active)} 个 → 可成路成分 {cands.mol_id.nunique()} 个"
                        f"（回溯剪枝 {len(active) - cands.mol_id.nunique()} 个），靶点 {cands.target_id.nunique()} 个，"
                        f"疾病 {cands.disease_id.nunique()} 个，候选通路 {len(cands)} 条")

        key, systems, rationale = [], [], ""
        if ctx.opt("use_prior", True):
            ing_tab = (cands.groupby("mol_id").agg(best=("kg_score", "max"), n_t=("target_id", "nunique"))
                       .sort_values("best", ascending=False).head(60))
            items = [{"id": m, "name": kg.ingredients[m]["display"], "en": kg.ingredients[m]["en"],
                      "n_targets": int(r.n_t)} for m, r in ing_tab.iterrows()]
            info = {"drug": drug_name, "type": bb.drug.get("type"), "category": bb.drug.get("category"),
                    "efficacy": bb.drug.get("efficacy") or bb.generalization.get("efficacy"),
                    "components": bb.drug.get("components"), "pharmacology": bb.generalization.get("pharmacology")}
            all_sys = sorted(set(cands.system))
            mode = "fast"  # 选择/排序/写作类任务用快思考；深度推理留给反思与泛化
            data = self.ask_json(ctx, prompts.GENERATION_PRIOR,
                                 {"drug_info": info, "candidate_ingredients": items, "disease_systems": all_sys},
                                 mode=mode, purpose="药理知识先验")
            valid = set(ing_tab.index)
            key = [m for m in data.get("key_ingredients", []) if m in valid]
            systems = [s for s in data.get("disease_systems", []) if s in all_sys]
            rationale = data.get("rationale", "")
            bb.prior = {"key_ingredients": [{"id": m, "name": kg.ingredients[m]["display"]} for m in key],
                        "disease_systems": systems, "rationale": rationale}
            self.think(ctx, f"知识先验：特征成分 {'、'.join(kg.ingredients[m]['display'] for m in key[:8])}；"
                            f"疾病方向 {'、'.join(systems)}")

        cands = cands.copy()
        # Personalized PageRank & Multi-Component Synergy Index over the drug's active subgraph
        if ctx.opt("use_synergy", True):
            sym_map = {int(tid): kg.targets[int(tid)].get("symbol", str(tid)) for tid in cands.target_id.unique()}
            synergy = compute_drug_synergy(cands.head(1500), target_symbols=sym_map)
            bb.synergy = synergy.to_dict()
            cands["f_target_ppr"] = cands.target_id.astype(int).map(lambda t: synergy.target_ppr.get(t, 0.0))
            cands["f_disease_ppr"] = cands.disease_id.astype(int).map(lambda d: synergy.disease_ppr.get(d, 0.0))
        else:
            cands["f_target_ppr"] = 0.0
            cands["f_disease_ppr"] = 0.0
        cands["f_prior_ing"] = cands.mol_id.isin(key).astype(float)
        cands["f_prior_dis"] = cands.system.isin(systems).astype(float)
        cands["gen_score"] = (
            cands.kg_score
            + W["prior_ing"] * cands.f_prior_ing
            + W["prior_dis"] * cands.f_prior_dis
            + 0.15 * cands.f_target_ppr
        )
        cands = cands.sort_values(["gen_score", "mol_id", "target_id", "disease_id"], ascending=[False, True, True, True])
        bb.candidates = cands

        top = select_diverse(cands, int(W["n_hypotheses"]))
        bb.hypotheses = [make_hypothesis(ctx, r, drug_name, bb.new_hid()) for r in top.itertuples()]
        bb.ranked_all = [{"mol_id": r.mol_id, "target_id": int(r.target_id), "disease_id": int(r.disease_id)}
                         for r in cands.head(100).itertuples()]
        ctx.emit("hypotheses", self.name, stage="generated", items=bb.snapshot(12), total=len(bb.hypotheses))
