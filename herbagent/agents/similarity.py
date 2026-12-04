"""相似度智能体（Proximity / Similarity Agent）。

两项职责：
1. **泛化推断** ``generalize``：药物未被知识图谱收录时——
   - 方剂：依据专业知识给出法定处方组成（君臣佐使），逐味链接到图谱药材；
   - 药材：推断主要化学成分 → 名称精确链接图谱成分；链接失败的用 PubChem 结构指纹做相似性检索并迁移靶点；
     同时借鉴植物亲缘/成分相近的已收录药材（低权重）；
   - 成分：链接或检索结构类似物。
2. **相似性聚类** ``cluster``：作用于同一“靶点-疾病”且成分结构高度相似（Tanimoto≥0.9）的候选通路合并去重，
   提升最终结果的多样性。
"""
from __future__ import annotations

import numpy as np

from ..config import ROLE_WEIGHT
from ..tools.base import RunContext
from ..tools.kg_tools import STRONG_LINK
from . import prompts
from .base import BaseAgent
from .state import Blackboard

SIMILAR_HERB_WEIGHT = 0.35


class SimilarityAgent(BaseAgent):
    name = "similarity"
    label = "相似度智能体"
    role = "未收录药物的泛化推断（组成/成分推断、结构相似性靶点迁移、亲缘药材借鉴），以及候选通路相似性聚类去重"
    tools = ["search_entity", "similar_ingredients"]

    # ------------------------------------------------------------------ 泛化
    def generalize(self, bb: Blackboard, ctx: RunContext) -> None:
        if bb.drug.get("seen"):
            self.think(ctx, "药物已被知识图谱收录，跳过泛化推断")
            return
        if not ctx.opt("use_generalization", True):
            self.think(ctx, "（消融设置）关闭泛化推断")
            return
        mention = bb.drug["mention"]
        data = self.ask_json(ctx, prompts.GENERALIZE, {"drug": mention, "question": bb.query},
                             mode=bb.thinking_mode, purpose="未收录药物泛化推断")
        dtype = data.get("drug_type") or "herb"
        rec = {"drug_type": dtype, "standard_name": data.get("standard_name") or mention,
               "efficacy": data.get("efficacy", ""), "pharmacology": data.get("pharmacology", ""),
               "components": [], "constituents": [], "analogs": [], "similar_herbs": []}
        linked_any = False

        if dtype == "formula":
            for c in data.get("components", []) or []:
                hit = ctx.linker.link(str(c.get("herb", "")), types=("herb",), min_score=STRONG_LINK)
                role = c.get("role") or "臣"
                rec["components"].append({"herb": c.get("herb"), "role": role, "linked": hit["name"] if hit else None})
                if hit:
                    linked_any = True
                    w = ROLE_WEIGHT.get(role, 0.8)
                    bb.herb_weights[hit["id"]] = max(bb.herb_weights.get(hit["id"], 0), w)
            ctx.track("search_entity", self.name, {"components": [c["herb"] for c in rec["components"]]},
                      lambda: None, summary={"linked": [c["linked"] for c in rec["components"] if c["linked"]],
                                             "unlinked": [c["herb"] for c in rec["components"] if not c["linked"]]})
            bb.drug.update(type="formula", components=[{"herb": c["linked"], "role": c["role"]}
                                                       for c in rec["components"] if c["linked"]])
            self.think(ctx, f"方剂拆解：{len(rec['components'])} 味药，已链接 "
                            f"{sum(1 for c in rec['components'] if c['linked'])} 味到知识图谱")

        if dtype in ("herb", "ingredient") or not linked_any:
            inferred: dict[str, float] = {}
            names = list(data.get("constituents") or []) + list(data.get("analogs") or [])
            if dtype == "ingredient":
                names.insert(0, {"en": mention, "cn": mention})
            unmatched = []
            for c in names:
                hit = None
                for nm in (c.get("en"), c.get("cn")):
                    if nm and not hit:
                        hit = ctx.linker.link(str(nm), types=("ingredient",), min_score=STRONG_LINK)
                if hit:
                    inferred[hit["id"]] = max(inferred.get(hit["id"], 0), 0.9)
                    rec["constituents"].append({"query": c.get("cn") or c.get("en"), "linked": hit["name"], "how": "名称链接"})
                elif c.get("en"):
                    unmatched.append(c)
            ctx.track("search_entity", self.name, {"constituents": len(names)}, lambda: None,
                      summary={"name_linked": len(inferred), "unmatched": len(unmatched)})
            for c in unmatched[:8]:  # 名称未命中：结构相似性检索并迁移
                sim = self.tool(ctx, "similar_ingredients", ingredient=c["en"], top_k=2, min_sim=0.85)
                for s in sim.get("similar", []):
                    conf = round(0.8 * s["similarity"], 3)
                    if conf > inferred.get(s["id"], 0):
                        inferred[s["id"]] = conf
                    rec["analogs"].append({"query": c.get("cn") or c["en"], "linked": s["name"],
                                           "similarity": s["similarity"], "how": "结构相似"})
            for h in data.get("similar_herbs", []) or []:
                hit = ctx.linker.link(str(h), types=("herb",), min_score=STRONG_LINK)
                if hit:
                    bb.herb_weights.setdefault(hit["id"], SIMILAR_HERB_WEIGHT)
                    rec["similar_herbs"].append(hit["name"])
            bb.inferred_ingredients.update(inferred)
            self.think(ctx, f"成分推断：名称链接 {len(rec['constituents'])} 个、结构相似迁移 {len(rec['analogs'])} 个；"
                            f"借鉴亲缘药材：{'、'.join(rec['similar_herbs']) or '无'}")
        bb.generalization = rec
        bb.drug["generalized"] = True

    # ------------------------------------------------------------------ 聚类去重
    def cluster(self, bb: Blackboard, ctx: RunContext, threshold: float = 0.9) -> None:
        fpm = ctx.kg.fingerprints
        if not bb.hypotheses or fpm is None:
            return
        ids, mat = fpm
        if not hasattr(ctx.kg, "_fp_pos"):
            ctx.kg._fp_pos = {m: i for i, m in enumerate(ids)}
        pos = ctx.kg._fp_pos

        def tanimoto(a: str, b: str) -> float:
            if a == b:
                return 1.0
            if a not in pos or b not in pos:
                return 0.0
            x, y = mat[pos[a]], mat[pos[b]]
            inter = np.logical_and(x, y).sum()
            return float(inter / max(np.logical_or(x, y).sum(), 1))

        kept, clusters = [], []
        for h in sorted(bb.hypotheses, key=lambda h: -h.scores.get("final", h.kg_score)):
            rep = next((k for k in kept if k.target["id"] == h.target["id"] and k.disease["id"] == h.disease["id"]
                        and tanimoto(k.ingredient["id"], h.ingredient["id"]) >= threshold), None)
            if rep is None:
                kept.append(h)
            else:
                c = next((c for c in clusters if c["rep"] == rep.hid), None)
                if c is None:
                    c = {"rep": rep.hid, "rep_label": rep.label(), "members": []}
                    clusters.append(c)
                c["members"].append(h.ingredient["name"])
                rep.history.append(f"合并结构相似成分：{h.ingredient['name']}")
        removed = len(bb.hypotheses) - len(kept)
        bb.hypotheses, bb.clusters = kept, clusters
        self.think(ctx, f"相似性聚类：合并 {removed} 条结构相似的冗余通路，保留 {len(kept)} 条" if removed
                   else f"相似性聚类：{len(kept)} 条候选通路无明显冗余")
