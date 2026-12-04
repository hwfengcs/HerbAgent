"""排名智能体：多维证据融合打分 + LLM 锦标赛式（列表式）重排。

- ``initial``：按生成得分初排，前 n_review 条进入反思核验，其余作为候补；
- ``final``：融合 图谱拓扑(校准) + 知识先验 + 文献共现 + 富集/PPI + 反思结论 得到证据分，
  再让 LLM 对前 10 条做列表式排序（类比锦标赛/Elo 的成对比较，但一次调用完成），
  按 Borda 计分与证据分排名加权融合。
"""
from __future__ import annotations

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
    role = "融合图谱拓扑、知识先验、文献与生物学证据打分，并以 LLM 锦标赛式列表重排确定最终排序"
    tools = []

    def initial(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        hs = sorted(bb.hypotheses, key=lambda h: -h.scores["gen"])
        for i, h in enumerate(hs):
            h.scores["final"] = h.scores["gen"]
            h.verdict = "pending" if i < W["n_review"] else "reserve"
        self.think(ctx, f"初排：前 {min(len(hs), int(W['n_review']))} 条进入反思核验，其余 "
                        f"{max(len(hs) - int(W['n_review']), 0)} 条作为候补")
        ctx.emit("hypotheses", self.name, stage="initial", items=bb.snapshot(12), total=len(bb.hypotheses))

    def final(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        active = [h for h in bb.hypotheses if h.verdict not in ("reject", "reserve", "superseded")]
        if len(active) < W["n_final"]:  # 候补补位
            reserve = sorted((h for h in bb.hypotheses if h.verdict == "reserve"), key=lambda h: -h.scores["gen"])
            active += reserve[: int(W["n_final"]) - len(active)]
        for h in active:
            h.scores["evidence"] = round(evidence_score(h, W), 4)
        active.sort(key=lambda h: -h.scores["evidence"])

        head = active[:10]
        llm_rank: dict[str, int] = {}
        if ctx.opt("use_tournament", True) and len(head) > 2:
            table = [{"hid": h.hid, "path": h.label(), "evidence": evidence_chain(h.evidence),
                      "td_source": h.evidence.get("td_source"), "tgt_conv": h.features.get("tgt_conv"),
                      "dis_conv": h.features.get("dis_conv"), "lit_ingredient_target": h.support.get("lit_it"),
                      "lit_target_disease": h.support.get("lit_ty"), "ppi_degree": h.support.get("ppi_degree"),
                      "kegg": h.support.get("kegg", [])[:2], "review": h.critique} for h in head]
            mode = "fast"  # 选择/排序/写作类任务用快思考；深度推理留给反思与泛化
            data = self.ask_json(ctx, prompts.RANKING,
                                 {"drug": bb.drug.get("name"), "efficacy": bb.drug.get("efficacy") or
                                  bb.generalization.get("efficacy"), "candidates": table}, mode=mode, purpose="锦标赛重排")
            order = [x for x in data.get("ranking", []) if any(h.hid == x for h in head)]
            llm_rank = {hid: i for i, hid in enumerate(dict.fromkeys(order))}
            for hid, reason in (data.get("reasons") or {}).items():
                h = bb.get(hid)
                if h:
                    h.support["rank_reason"] = reason
        n = len(head)
        a = W["llm_blend"] if llm_rank else 0.0
        for i, h in enumerate(head):
            borda_e = 1 - i / n
            borda_l = 1 - llm_rank.get(h.hid, n - 1) / n
            h.scores["final"] = round(10 + (1 - a) * borda_e + a * borda_l, 4)   # 头部整体高于其余
        for h in active[10:]:
            h.scores["final"] = h.scores["evidence"]
        for h in bb.hypotheses:
            if h not in active:
                h.scores["final"] = -99.0
        # 多样性约束：限制同一成分 / 靶点 / 疾病在最终输出中的重复次数（贪心，不足时放宽）
        ordered = sorted(active, key=lambda h: -h.scores["final"])
        k = int(W["n_final"])
        picked: list = []
        for scale in (1, 2, 99):
            for h in ordered:
                if len(picked) >= k:
                    break
                if h in picked:
                    continue
                ci = sum(1 for x in picked if x.ingredient["id"] == h.ingredient["id"])
                ct = sum(1 for x in picked if x.target["id"] == h.target["id"])
                cd = sum(1 for x in picked if x.disease["id"] == h.disease["id"])
                if ci < W["div_ing"] * scale and ct < W["div_tgt"] * scale and cd < W["div_dis"] * scale:
                    picked.append(h)
        for i, h in enumerate(picked):
            h.scores["fused"] = h.scores["final"]
            h.scores["final"] = round(100 - i, 4)
        if llm_rank:
            moved = sum(1 for i, h in enumerate(sorted(head, key=lambda x: -x.scores["final"])) if h is not head[i])
            self.think(ctx, f"证据融合打分完成；LLM 锦标赛重排调整了 {moved} 条通路的位置")
        else:
            self.think(ctx, "证据融合打分完成")
        ctx.emit("hypotheses", self.name, stage="final", items=bb.snapshot(12), total=len(active))
