"""规划智能体：解析问题 → 实体链接 → 选择思考模式 → 制定执行计划 → 检索记忆范例。"""
from __future__ import annotations

from ..tools.base import RunContext
from ..tools.kg_tools import STRONG_LINK
from . import prompts
from .base import BaseAgent
from .memory import CaseMemory
from .state import Blackboard

_MEMORY: CaseMemory | None = None


def _memory() -> CaseMemory:
    global _MEMORY
    if _MEMORY is None:
        _MEMORY = CaseMemory()
    return _MEMORY


class PlannerAgent(BaseAgent):
    name = "planner"
    label = "规划智能体"
    role = "解析问题与实体链接，按问题复杂度选择快/标准/慢思考模式，制定多智能体执行计划"
    tools = ["search_entity", "get_formula_composition", "get_herb_profile", "get_ingredient_herbs"]

    def run(self, bb: Blackboard, ctx: RunContext) -> None:
        parsed = self.ask_json(ctx, prompts.PLANNER, bb.query, mode="fast", purpose="问题解析")
        mention = (parsed.get("drug_mention") or bb.query).strip()
        self.think(ctx, f"识别到待分析药物：「{mention}」（{parsed.get('mention_type', 'unknown')}）")

        res = self.tool(ctx, "search_entity", query=mention)
        hits = [h for h in res["results"] if h["type"] in ("formula", "herb", "ingredient") and h["score"] >= STRONG_LINK]
        hit = hits[0] if hits else None
        drug = {"mention": mention, "name": mention, "seen": False, "type": parsed.get("mention_type", "unknown")}

        if hit and hit["type"] == "formula":
            comp = self.tool(ctx, "get_formula_composition", formula=hit["name"])
            for c in comp["components"]:
                c["pinyin"] = ctx.kg.herbs[c["herb_id"]]["pinyin"]
            drug.update(name=hit["name"], type="formula", id=hit["id"], seen=True, components=comp["components"],
                        efficacy=comp.get("efficacy"), indication=comp.get("indication"), category="中成药")
            bb.herb_weights = {c["herb_id"]: c["weight"] for c in ctx.view.formula_components(hit["id"])}
            self.think(ctx, "方剂组成：" + "、".join(f"{c['herb']}({c['role']})" for c in comp["components"]))
        elif hit and hit["type"] == "herb":
            prof = self.tool(ctx, "get_herb_profile", herb=hit["name"])
            drug.update(name=hit["name"], type="herb", id=hit["id"], seen=True, category=prof["category"],
                        efficacy=prof["efficacy"], n_active=prof["n_active_ingredients"],
                        pinyin=ctx.kg.herbs[hit["id"]]["pinyin"], latin=prof["latin"])
            bb.herb_weights = {hit["id"]: 1.0}
            self.think(ctx, f"{hit['name']}：{prof['category']}，图谱收录活性成分 {prof['n_active_ingredients']} 个")
        elif hit and hit["type"] == "ingredient":
            src = self.tool(ctx, "get_ingredient_herbs", ingredient=hit["name"])
            drug.update(name=hit["name"], type="ingredient", id=hit["id"], seen=True, source_herbs=src.get("herbs", [])[:8])
            bb.inferred_ingredients = {hit["id"]: 1.0}
            self.think(ctx, f"输入为单体成分，来源药材：{'、'.join(src.get('herbs', [])[:6])}")
        else:
            self.think(ctx, f"知识图谱未收录「{mention}」，将交由相似度智能体进行泛化推断")
        bb.drug = drug

        # 可选的疾病限定
        focus = parsed.get("disease_focus")
        if focus:
            d = ctx.linker.link(focus, types=("disease",), min_score=0.75)
            if d:
                bb.plan["disease_id"], bb.plan["disease_name"] = d["id"], d["name"]
                self.think(ctx, f"问题限定疾病：{d['name']}")

        # 思考模式路由（快 / 标准 / 慢）
        forced = ctx.opt("thinking", "auto")
        if forced in ("fast", "standard", "slow"):
            bb.thinking_mode = forced
        else:
            bb.thinking_mode = "slow" if not drug["seen"] else "standard"
        mode_cn = {"fast": "快思考", "standard": "标准思考", "slow": "慢思考"}[bb.thinking_mode]
        self.think(ctx, f"思考模式路由：{mode_cn}（{'未收录药物需深度推断' if not drug['seen'] else '图谱已收录，常规推理'}）")

        # 记忆检索：同功效类别的训练集范例（方剂取权重最高的君药类别）
        cat = drug.get("category") if drug.get("type") == "herb" else None
        if not cat and bb.herb_weights:
            cat = ctx.kg.herbs[max(bb.herb_weights, key=bb.herb_weights.get)]["category"]
        bb.memory_hits = _memory().retrieve(cat, exclude=drug["name"])
        if bb.memory_hits:
            self.think(ctx, f"记忆检索：找到同类（{cat}）范例 {', '.join(m['drug'] for m in bb.memory_hits)}")

        steps = []
        if not drug["seen"]:
            steps.append({"agent": "similarity", "goal": "推断未收录药物的组成/成分，结构相似性迁移"})
        steps += [
            {"agent": "generation", "goal": "图谱束搜索生成候选四跳通路，融合LLM知识先验"},
            {"agent": "similarity", "goal": "候选通路相似性聚类去重"},
            {"agent": "ranking", "goal": "多维证据初排"},
            {"agent": "reflection", "goal": "图谱/文献/富集/PPI 核验与审稿"},
            {"agent": "evolution", "goal": "替换薄弱环节、补位与多样化"},
            {"agent": "ranking", "goal": "证据融合 + LLM 锦标赛重排"},
            {"agent": "meta_review", "goal": "汇总结论并生成可解释性报告"},
        ]
        bb.plan.update(parsed=parsed, steps=steps, thinking_mode=bb.thinking_mode)
        ctx.emit("plan", self.name, drug=drug, steps=steps, thinking_mode=bb.thinking_mode)
