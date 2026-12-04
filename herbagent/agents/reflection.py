"""反思智能体：对候选通路做多源核验并给出审稿意见。

1. 生物学验证：对药物核心靶点集做 KEGG 富集（超几何检验）与 STRING PPI 网络分析；
2. 文献验证：逐条统计“成分-靶点”“靶点-疾病”在 PubMed 摘要中的共现文献；
3. LLM 审稿（按路由选择的思考模式）：综合证据给出 keep / revise(指出薄弱跳) / reject。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..tools.base import RunContext
from ..tools.literature import entity_record_terms, pair_support
from . import prompts
from .base import BaseAgent
from .scoring import evidence_chain
from .state import Blackboard, Hypothesis


def lit_pair(agent: BaseAgent, ctx: RunContext, a: tuple, b: tuple, names: tuple) -> dict:
    """按实体 ID 统计文献共现（记录为“文献共现检索”工具调用）。"""
    ta, tb = entity_record_terms(ctx.kg, *a), entity_record_terms(ctx.kg, *b)
    res = ctx.track("literature_cooccurrence", agent.name, {"entity_a": names[0], "entity_b": names[1]},
                    lambda: pair_support(ta, tb))
    return res if isinstance(res, dict) else {}


def literature_check(agent: BaseAgent, ctx: RunContext, hs: list[Hypothesis]) -> None:
    """为一组假设补充文献共现证据（并发请求，结果有缓存）。"""
    def work(h: Hypothesis):
        if "lit_it" not in h.support:
            r = lit_pair(agent, ctx, ("ingredient", h.ingredient["id"]), ("target", h.target["id"]),
                         (h.ingredient["name"], h.target["symbol"]))
            h.support["lit_it"], h.support["papers_it"] = r.get("hits", 0), r.get("papers", [])[:2]
        if "lit_ty" not in h.support:
            r = lit_pair(agent, ctx, ("target", h.target["id"]), ("disease", h.disease["id"]),
                         (h.target["symbol"], h.disease["name"]))
            h.support["lit_ty"], h.support["papers_ty"] = r.get("hits", 0), r.get("papers", [])[:2]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(work, hs))


class ReflectionAgent(BaseAgent):
    name = "reflection"
    label = "反思智能体"
    role = "对候选通路逐跳核验（图谱证据、文献共现、KEGG 富集、PPI 网络），以审稿人视角给出保留/修订/拒绝意见"
    tools = ["verify_path", "literature_cooccurrence", "enrichment_analysis", "ppi_network", "target_function"]

    def run(self, bb: Blackboard, ctx: RunContext, round_no: int = 1) -> None:
        review = [h for h in bb.hypotheses if h.verdict == "pending"]
        if not review:
            return
        if round_no > 1:
            self.think(ctx, f"第 {round_no} 轮审稿：审查演化新增的 {len(review)} 条假设")

        # ---------------- 1. 生物学验证（首轮计算，后续轮次复用） ----------------
        if ctx.opt("use_bio", True) and not bb.bio and bb.candidates is not None and not bb.candidates.empty:
            top_t = list(dict.fromkeys(bb.candidates.target_id.astype(int).tolist()))[:60]
            genes = sorted({ctx.kg.targets[t]["symbol"] for t in top_t if ctx.kg.targets[t]["symbol"]}
                           | {h.target["symbol"] for h in review})
            enr = self.tool(ctx, "enrichment_analysis", genes=genes, library="KEGG", top_k=15)
            ppi = self.tool(ctx, "ppi_network", genes=genes, top_k=10)
            sig = [t for t in enr.get("terms", []) if t["padj"] < 0.05]
            gene2terms: dict[str, list] = {}
            for t in sig:
                for g in t["genes"]:
                    gene2terms.setdefault(g, []).append(t["term"])
            degree = ppi.get("degree", {})
            bb.bio = {"kegg": enr.get("terms", [])[:10], "n_genes": len(genes), "hubs": ppi.get("hubs", []),
                      "ppi_edges": ppi.get("edges", [])[:80], "n_ppi_edges": ppi.get("n_edges", 0),
                      "gene2terms": gene2terms, "degree": degree}
            self.think(ctx, f"KEGG 富集：{len(sig)} 条显著通路（如 {'、'.join(t['term'] for t in sig[:3])}）；"
                            f"PPI 核心靶点：{'、'.join(x['gene'] for x in ppi.get('hubs', [])[:5])}")

        for h in review:
            if "kegg" not in h.support:
                h.support["kegg"] = bb.bio.get("gene2terms", {}).get(h.target["symbol"], [])[:3]
                h.support["ppi_degree"] = int(bb.bio.get("degree", {}).get(h.target["symbol"], 0))

        # ---------------- 2. 文献验证 ----------------
        if ctx.opt("use_literature", True):
            literature_check(self, ctx, review)
            n_sup = sum(1 for h in review if h.support.get("lit_it") and h.support.get("lit_ty"))
            self.think(ctx, f"文献核验：{n_sup}/{len(review)} 条通路的两跳关联均有 PubMed 摘要共现支持")

        # ---------------- 3. LLM 审稿 ----------------
        table = [{"hid": h.hid, "path": h.label(), "ingredient_en": h.ingredient["en"],
                  "druglike": h.features.get("druglike"), "evidence": evidence_chain(h.evidence),
                  "td_source": h.evidence.get("td_source"), "tgt_conv": h.features.get("tgt_conv"),
                  "dis_conv": h.features.get("dis_conv"), "lit_ingredient_target": h.support.get("lit_it"),
                  "lit_target_disease": h.support.get("lit_ty"), "kegg": h.support.get("kegg", [])[:2],
                  "ppi_degree": h.support.get("ppi_degree")} for h in review]
        info = {"drug": bb.drug.get("name"), "type": bb.drug.get("type"), "category": bb.drug.get("category"),
                "efficacy": bb.drug.get("efficacy") or bb.generalization.get("efficacy"),
                "pharmacology": bb.generalization.get("pharmacology")}
        # 首轮审稿用标准思考（用户强制慢思考时用慢思考）；后续轮次只审新增假设，用快思考
        forced = ctx.opt("thinking", "auto")
        mode = "fast" if (bb.thinking_mode == "fast" or round_no > 1) else ("slow" if forced == "slow" else "standard")
        data = self.ask_json(ctx, prompts.REFLECTION, {"drug": info, "hypotheses": table},
                             mode=mode, purpose=f"审稿核验（第{round_no}轮）")
        counts = {"keep": 0, "revise": 0, "reject": 0}
        items = []
        for r in data.get("reviews", []) or []:
            h = bb.get(str(r.get("hid")))
            v = r.get("verdict")
            if h is None or v not in counts:
                continue
            h.verdict, h.critique = v, r.get("critique", "")
            h.support["weak_hop"] = r.get("weak_hop") if v == "revise" else None
            counts[v] += 1
            items.append({"hid": h.hid, "path": h.label(), "verdict": v, "weak_hop": h.support["weak_hop"],
                          "critique": h.critique})
        for h in review:  # LLM 漏审的条目视为保留
            if h.verdict == "pending":
                h.verdict = "keep"
        bb.reviews.append({"round": round_no, "overall": data.get("overall", ""), "counts": counts, "items": items})
        self.think(ctx, f"审稿结论：保留 {counts['keep']}、修订 {counts['revise']}、拒绝 {counts['reject']}。"
                        f"{data.get('overall', '')}")
        ctx.emit("review", self.name, round=round_no, counts=counts, items=items, overall=data.get("overall", ""))
