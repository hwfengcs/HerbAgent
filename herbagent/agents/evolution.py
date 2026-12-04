"""演化智能体：根据反思意见对假设进行“变异”与补位，实现 生成—辩论—演化 闭环。

- revise：针对被指出的薄弱跳（成分 / 靶点 / 疾病），在候选池中寻找保持其余两跳不变的替代方案；
  只有当替代方案的综合证据分高于原假设时才替换（优胜劣汰），否则保留原假设并降权；
- reject：移除；
- 补位与多样化：从全部候选通路中补充新假设——优先选择疾病方向符合药物功效（知识先验）的通路，
  并限制同一成分 / 靶点的重复，避免结果坍缩到少数“明星成分”（如槲皮素）或单一疾病。
新产生的假设标记为待审（pending），在下一轮反思中接受审稿；最后一轮新增的假设直接进入终排。
"""
from __future__ import annotations

from ..tools.base import RunContext
from .base import BaseAgent
from .generation import make_hypothesis
from .ranking import evidence_score
from .reflection import literature_check
from .scoring import load_agent_weights
from .state import Blackboard

HOP_CN = {"ingredient": "成分", "target": "靶点", "disease": "疾病"}
ACTIVE = ("keep", "pending", "revise")


class EvolutionAgent(BaseAgent):
    name = "evolution"
    label = "演化智能体"
    role = "依据反思意见对薄弱环节做定向替换（变异+选择）、对被拒假设补位，并保证结果的多样性"
    tools = ["find_mechanism_paths", "literature_cooccurrence"]

    def run(self, bb: Blackboard, ctx: RunContext, last_round: bool = True) -> None:
        W = load_agent_weights(ctx)
        cands = bb.candidates
        if cands is None or cands.empty:
            return
        drug = bb.drug.get("name") or bb.drug.get("mention")
        used = {h.key for h in bb.hypotheses}
        changes, new_hyps = [], []

        def count(field: str, value) -> int:
            return sum(1 for x in bb.hypotheses + new_hyps if x.verdict in ACTIVE and x.__dict__[field]["id"] == value)

        # ---------------- 1. 定向变异 + 选择 ----------------
        for h in [h for h in bb.hypotheses if h.verdict == "revise" and not h.support.get("evolved")]:
            h.support["evolved"] = True
            weak = h.support.get("weak_hop") or "disease"
            m, t, d = h.ingredient["id"], int(h.target["id"]), int(h.disease["id"])
            if weak == "ingredient":
                alt = cands[(cands.target_id == t) & (cands.disease_id == d) & (cands.mol_id != m)]
            elif weak == "target":
                alt = cands[(cands.mol_id == m) & (cands.disease_id == d) & (cands.target_id != t)]
            else:
                alt = cands[(cands.mol_id == m) & (cands.target_id == t) & (cands.disease_id != d)]
            alt = alt[[(r.mol_id, int(r.target_id), int(r.disease_id)) not in used and count("ingredient", r.mol_id) < 2
                       for r in alt.itertuples()]].head(3)
            if alt.empty:  # 无替代方案：保留原假设（仍为 revise，由排名智能体降权）
                h.history.append(f"未找到可替换的{HOP_CN.get(weak, weak)}，保留原假设")
                continue
            options = [make_hypothesis(ctx, r, drug, "H?", origin="evolution") for r in alt.itertuples()]
            if ctx.opt("use_literature", True):
                literature_check(self, ctx, options)
            for o in options:
                if weak != "target":  # 同靶点的替代方案继承富集 / PPI 证据
                    o.support.update({k: v for k, v in h.support.items() if k in ("kegg", "ppi_degree")})
                o.verdict = "keep"
            best = max(options, key=lambda o: evidence_score(o, W))
            if evidence_score(best, W) <= evidence_score(h, W):
                h.history.append(f"候选替代均不优于原假设，保留（薄弱环节：{HOP_CN.get(weak, weak)}）")
                changes.append({"type": "retain", "from": h.hid, "hop": weak, "label": h.label()})
                continue
            best.hid = bb.new_hid()
            best.verdict = "pending" if not last_round else "keep"
            old = {"ingredient": h.ingredient["name"], "target": h.target["symbol"], "disease": h.disease["name"]}[weak]
            new = {"ingredient": best.ingredient["name"], "target": best.target["symbol"], "disease": best.disease["name"]}[weak]
            best.history = [f"由 {h.hid} 演化：替换{HOP_CN.get(weak, weak)} {old} → {new}"]
            h.verdict = "superseded"
            new_hyps.append(best)
            used.add(best.key)
            changes.append({"type": "mutate", "from": h.hid, "to": best.hid, "hop": weak, "old": old, "new": new,
                            "label": best.label()})

        for h in bb.hypotheses:
            if h.verdict == "reject" and not h.support.get("logged"):
                h.support["logged"] = True
                changes.append({"type": "reject", "from": h.hid, "label": h.label(), "reason": h.critique})

        # ---------------- 2. 补位 + 多样化 ----------------
        active = [h for h in bb.hypotheses + new_hyps if h.verdict in ACTIVE]
        need = int(W["n_final"]) + 2 - len(active)
        systems = set(bb.prior.get("disease_systems") or [])
        sys_seen = {h.disease["system"] for h in active}
        pool = cands
        if systems:  # 优先符合功效方向（知识先验）的疾病系统
            pool = cands.assign(_ok=cands.system.isin(systems)).sort_values(["_ok", "gen_score"], ascending=False)
        added = []
        for r in pool.itertuples():
            if len(added) >= max(need, 0) + (2 if len(sys_seen) < 3 else 0) or len(added) >= 8:
                break
            key = (r.mol_id, int(r.target_id), int(r.disease_id))
            if key in used or count("ingredient", r.mol_id) >= 2 or count("target", int(r.target_id)) >= 2:
                continue
            if need <= 0 and r.system in sys_seen:  # 名额已满时只补充能扩展疾病系统的通路
                continue
            h = make_hypothesis(ctx, r, drug, bb.new_hid(), origin="evolution")
            h.verdict = "pending" if not last_round else "keep"
            h.history.append("依据审稿意见补位（优先符合功效方向的疾病）")
            new_hyps.append(h)
            added.append(h)
            used.add(key)
            sys_seen.add(r.system)
            need -= 1
        if added:
            gene2terms, degree = bb.bio.get("gene2terms", {}), bb.bio.get("degree", {})
            for h in added:
                h.support["kegg"] = gene2terms.get(h.target["symbol"], [])[:3]
                h.support["ppi_degree"] = int(degree.get(h.target["symbol"], 0))
            if ctx.opt("use_literature", True):
                literature_check(self, ctx, added)
            for h in added:
                changes.append({"type": "promote", "to": h.hid, "label": h.label()})

        bb.hypotheses.extend(new_hyps)
        bb.evolution_log.extend(changes)
        n_mut = sum(1 for c in changes if c["type"] == "mutate")
        n_rej = sum(1 for c in changes if c["type"] == "reject")
        self.think(ctx, f"演化完成：定向替换 {n_mut} 条，移除 {n_rej} 条，补位 {len(added)} 条"
                        + ("" if last_round else "；新假设将进入下一轮审稿"))
        ctx.emit("evolution", self.name, changes=changes)

    @staticmethod
    def has_pending(bb: Blackboard) -> bool:
        return any(h.verdict == "pending" for h in bb.hypotheses)
