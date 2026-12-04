"""Ranking Agent: Dempster-Shafer Belief Fusion + Bradley-Terry / RRF + Submodular MMR.

- ``initial``: ranks generated hypotheses by generation score and dispatches Top-N to Reflection;
- ``final``:
  1. Fuses multi-modal evidence (KG, literature, KEGG, PPI, peer review) into both
     calibrated scalar scores and Dempster-Shafer ``EvidenceBelief`` intervals;
  2. Runs single-call listwise LLM tournament reranking converted via Bradley-Terry MLE;
  3. Aggregates Evidence rank, Dempster-Shafer belief rank, and Bradley-Terry rank via
     scale-invariant Reciprocal Rank Fusion (RRF);
  4. Selects Top-K final pathways via Submodular Maximal Marginal Relevance (MMR).
"""
from __future__ import annotations

from ..algorithms.belief_fusion import fuse_hypothesis_evidence
from ..algorithms.tournament import bradley_terry_mle, reciprocal_rank_fusion, submodular_mmr_select
from ..tools.base import RunContext
from . import prompts
from .base import BaseAgent
from .scoring import evidence_chain, lit_score, load_agent_weights
from .state import Blackboard


def evidence_score(h, W: dict) -> float:
    sp = h.support
    s = h.scores.get("gen", h.kg_score)
    s += W["lit_it"] * lit_score(sp.get("lit_it")) + W["lit_ty"] * lit_score(sp.get("lit_ty"))
    s += W["bio_kegg"] * (1.0 if sp.get("kegg") else 0.0) + W["bio_hub"] * min(sp.get("ppi_degree", 0) / 10.0, 1.0)
    s += {"keep": W["verdict_keep"], "revise": W["verdict_revise"]}.get(h.verdict, 0.0)
    return s


class RankingAgent(BaseAgent):
    name = "ranking"
    label = "排名智能体"
    role = "通过 Dempster-Shafer 多源信念融合、Bradley-Terry/RRF 锦标赛重排与子模 MMR 多样性优化确定最终通路排序"
    tools = []

    def initial(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        hs = sorted(bb.hypotheses, key=lambda h: -h.scores["gen"])
        for i, h in enumerate(hs):
            h.scores["final"] = h.scores["gen"]
            h.verdict = "pending" if i < W["n_review"] else "reserve"
        self.think(
            ctx,
            f"初排：前 {min(len(hs), int(W['n_review']))} 条进入反思核验，其余 "
            f"{max(len(hs) - int(W['n_review']), 0)} 条作为候补",
        )
        ctx.emit("hypotheses", self.name, stage="initial", items=bb.snapshot(12), total=len(bb.hypotheses))

    def final(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        active = [h for h in bb.hypotheses if h.verdict not in ("reject", "reserve", "superseded")]
        if len(active) < W["n_final"]:
            reserve = sorted((h for h in bb.hypotheses if h.verdict == "reserve"), key=lambda h: -h.scores["gen"])
            active += reserve[: int(W["n_final"]) - len(active)]

        # 1. Calibrated scalar evidence + Dempster-Shafer multi-modal belief fusion
        for h in active:
            h.scores["evidence"] = round(evidence_score(h, W), 4)
            belief = fuse_hypothesis_evidence(h)
            h.support["belief"] = belief.to_dict()
            h.scores["belief"] = round(belief.expected_probability, 4)

        active.sort(key=lambda h: -h.scores["evidence"])
        head = active[:10]

        # 2. Listwise LLM tournament -> pairwise comparisons -> Bradley-Terry MLE strengths
        llm_order: list[str] = []
        if ctx.opt("use_tournament", True) and len(head) > 2:
            table = [
                {
                    "hid": h.hid,
                    "path": h.label(),
                    "evidence": evidence_chain(h.evidence),
                    "td_source": h.evidence.get("td_source"),
                    "tgt_conv": h.features.get("tgt_conv"),
                    "dis_conv": h.features.get("dis_conv"),
                    "lit_ingredient_target": h.support.get("lit_it"),
                    "lit_target_disease": h.support.get("lit_ty"),
                    "ppi_degree": h.support.get("ppi_degree"),
                    "kegg": h.support.get("kegg", [])[:2],
                    "belief": h.scores.get("belief"),
                    "review": h.critique,
                }
                for h in head
            ]
            data = self.ask_json(
                ctx,
                prompts.RANKING,
                {
                    "drug": bb.drug.get("name"),
                    "efficacy": bb.drug.get("efficacy") or bb.generalization.get("efficacy"),
                    "candidates": table,
                },
                mode="fast",
                purpose="锦标赛重排",
            )
            valid_ids = {h.hid for h in head}
            llm_order = list(dict.fromkeys(x for x in data.get("ranking", []) if x in valid_ids))
            for hid, reason in (data.get("reasons") or {}).items():
                h = bb.get(hid)
                if h:
                    h.support["rank_reason"] = reason

        # 3. Multi-signal Reciprocal Rank Fusion (Evidence + DST Belief + Bradley-Terry LLM)
        ev_order = [h.hid for h in head]
        ds_order = [h.hid for h in sorted(head, key=lambda x: (-x.scores["belief"], -x.scores["evidence"]))]

        rankings = [ev_order, ds_order]
        weights = [1.0 - W["llm_blend"], 0.35]
        if llm_order:
            # Convert listwise LLM order into pairwise wins and estimate Bradley-Terry ratings
            comparisons = [
                (llm_order[i], llm_order[j])
                for i in range(len(llm_order))
                for j in range(i + 1, len(llm_order))
            ]
            bt_scores = bradley_terry_mle([h.hid for h in head], comparisons)
            bt_order = [hid for hid, _ in sorted(bt_scores.items(), key=lambda kv: -kv[1])]
            rankings.append(bt_order)
            weights.append(W["llm_blend"])

        rrf_scores = reciprocal_rank_fusion(rankings, weights=weights, k=10)
        for h in head:
            h.scores["rrf"] = round(rrf_scores.get(h.hid, 0.0), 5)
            h.scores["final"] = round(10.0 + 100.0 * rrf_scores.get(h.hid, 0.0), 4)
        for h in active[10:]:
            h.scores["final"] = h.scores["evidence"]
        for h in bb.hypotheses:
            if h not in active:
                h.scores["final"] = -99.0

        # 4. Submodular MMR selection balancing relevance vs multi-entity overlap
        k = int(W["n_final"])
        picked = submodular_mmr_select(
            active,
            relevance_fn=lambda h: h.scores["final"],
            k=k,
            lambda_rel=0.72,
            hard_caps={"ingredient": int(W["div_ing"]), "target": int(W["div_tgt"]), "disease": int(W["div_dis"])},
        )
        for i, h in enumerate(picked):
            h.scores["fused"] = h.scores["final"]
            h.scores["final"] = round(100 - i, 4)

        if llm_order:
            moved = sum(1 for i, h in enumerate(sorted(head, key=lambda x: -x.scores["final"])) if h is not head[i])
            self.think(ctx, f"DST 信念融合 + Bradley-Terry/RRF 重排 + 子模 MMR 选优完成（调整 {moved} 条排序）")
        else:
            self.think(ctx, "DST 信念融合 + 子模 MMR 多样性选优完成")
        ctx.emit("hypotheses", self.name, stage="final", items=bb.snapshot(12), total=len(active))
