"""元评审智能体：汇总多智能体结论，撰写最终的机制解析报告（可解释性话语）。"""
from __future__ import annotations

from ..algorithms.grounding import audit_pathway_explanation, bind_inline_citations
from ..tools.base import RunContext
from . import prompts
from .base import BaseAgent
from .scoring import evidence_chain, load_agent_weights, template_explanation
from .state import Blackboard


class MetaReviewAgent(BaseAgent):
    name = "meta_review"
    label = "元评审智能体"
    role = "汇总生成-排序-反思-演化的结论，输出最终四跳通路与忠实于证据的可解释性报告，并写入记忆"
    tools = []

    def run(self, bb: Blackboard, ctx: RunContext) -> None:
        W = load_agent_weights(ctx)
        final = [h for h in sorted(bb.hypotheses, key=lambda h: -h.scores.get("final", -99))
                 if h.verdict not in ("reject", "superseded", "reserve")][: int(W["n_final"])]
        if not final:
            bb.final = {"summary": f"未能为「{bb.drug.get('name')}」找到可靠的作用通路。", "paths": [],
                        "confidence": "low", "confidence_reason": "图谱与推断均未得到可成路的证据", "limitations": ""}
            return

        table = []
        for h in final:
            p_it = (h.support.get("papers_it") or [{}])[0].get("title")
            p_ty = (h.support.get("papers_ty") or [{}])[0].get("title")
            table.append({"hid": h.hid, "path": h.label(), "via_herb": h.via_herb, "evidence": evidence_chain(h.evidence),
                          "td_source": h.evidence.get("td_source"), "lit_ingredient_target": h.support.get("lit_it"),
                          "example_paper_it": p_it, "lit_target_disease": h.support.get("lit_ty"),
                          "example_paper_ty": p_ty, "kegg": h.support.get("kegg", [])[:2],
                          "ppi_degree": h.support.get("ppi_degree"), "target_cn": h.target.get("cn"),
                          "review": h.critique, "history": h.history[-1:] if h.history else []})
        context = {
            "drug": bb.drug.get("name"), "type": bb.drug.get("type"), "category": bb.drug.get("category"),
            "efficacy": bb.drug.get("efficacy") or bb.generalization.get("efficacy"),
            "components": bb.drug.get("components"),
            "generalization": {k: bb.generalization.get(k) for k in ("drug_type", "similar_herbs")} if bb.generalization else None,
            "kegg_top": [f"{t['term']}({t['gene_ratio']})" for t in bb.bio.get("kegg", [])[:6]],
            "ppi_hubs": [x["gene"] for x in bb.bio.get("hubs", [])[:6]],
            "final_paths": table,
            "style_examples": bb.memory_hits,
        }
        mode = "fast"  # 选择/排序/写作类任务用快思考；深度推理留给反思与泛化
        data = self.ask_json(ctx, prompts.META_REVIEW, context, mode=mode, purpose="撰写机制解析报告")
        exp = {str(p.get("hid")): p.get("explanation", "") for p in data.get("paths", []) or []}
        audits = []
        for h in final:
            raw_exp = exp.get(h.hid) or template_explanation(h)
            audit = audit_pathway_explanation(h, raw_exp)
            h.support["grounding"] = audit.to_dict()
            h.explanation = bind_inline_citations(raw_exp, audit) if ctx.opt("bind_citations", True) else raw_exp
            audits.append(audit)
        mean_grounding = round(sum(a.grounding_score for a in audits) / len(audits), 4) if audits else 0.0
        bb.final = {
            "summary": data.get("summary") or "；".join(h.explanation for h in final[:2]),
            "confidence": data.get("confidence", "medium"),
            "confidence_reason": data.get("confidence_reason", ""),
            "limitations": data.get("limitations", "成分-靶点关系主要来自 TCMSP 计算预测，结论需实验验证。"),
            "hids": [h.hid for h in final],
            "grounding": {
                "mean_score": mean_grounding,
                "unverified_pmids": sum(len(a.unverified_pmids) for a in audits),
            },
        }
        self.think(ctx, f"报告完成：输出 {len(final)} 条机制通路，置信度 {bb.final['confidence']}，证据忠实度审计 {mean_grounding:.0%}")
