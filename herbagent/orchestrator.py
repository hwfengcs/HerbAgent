"""多智能体编排器（Supervisor）。

工作流（生成—辩论—演化）：

    规划 → [相似度·泛化] → 生成 → 相似度·聚类 → 排名·初排 → 反思 → 演化 → 排名·终排 → 元评审
                                                     ↑__________________________|
                                                       （演化结果回到排名，形成闭环）

各智能体共享一块黑板（:class:`Blackboard`），通过 :class:`RunContext` 调用三类工具，
运行过程以事件流形式实时推送（前端据此点亮架构图节点、展示工具调用时间线）。

消融开关（options）：use_generalization / use_prior / use_bio / use_literature / use_reflection / use_tournament；
thinking：auto | fast | standard | slow。
"""
from __future__ import annotations

import time
from typing import Callable

from .agents.evolution import EvolutionAgent
from .agents.generation import GenerationAgent
from .agents.memory import save_run
from .agents.meta_review import MetaReviewAgent
from .agents.planner import PlannerAgent
from .agents.ranking import RankingAgent
from .agents.reflection import ReflectionAgent
from .agents.scoring import evidence_chain, template_explanation
from .agents.similarity import SimilarityAgent
from .agents.state import Blackboard, to_jsonable
from .engine.dag import ExecutionReport, StageTelemetry
from .engine.observability import METRICS
from .kg.graph import KGView, get_kg
from .llm import LLMClient
from .tools.base import TOOLS, RunContext

# ---------------------------------------------------------------- 架构描述（前端可视化 / 文档）
ARCHITECTURE = {
    "agents": [
        {"id": "planner", "label": "规划智能体", "en": "Planner", "layer": "coordination"},
        {"id": "similarity", "label": "相似度智能体", "en": "Similarity", "layer": "reasoning"},
        {"id": "generation", "label": "生成智能体", "en": "Generation", "layer": "reasoning"},
        {"id": "ranking", "label": "排名智能体", "en": "Ranking", "layer": "reasoning"},
        {"id": "reflection", "label": "反思智能体", "en": "Reflection", "layer": "reasoning"},
        {"id": "evolution", "label": "演化智能体", "en": "Evolution", "layer": "reasoning"},
        {"id": "meta_review", "label": "元评审智能体", "en": "Meta-review", "layer": "coordination"},
    ],
    "flow": [
        ["user", "planner"], ["planner", "similarity"], ["similarity", "generation"], ["generation", "ranking"],
        ["ranking", "reflection"], ["reflection", "evolution"], ["evolution", "ranking"], ["ranking", "meta_review"],
        ["meta_review", "user"], ["planner", "memory"], ["meta_review", "memory"],
    ],
    "stages": [
        {"agent": "planner", "method": "run", "title": "问题解析与规划"},
        {"agent": "similarity", "method": "generalize", "title": "泛化推断"},
        {"agent": "generation", "method": "run", "title": "候选通路生成"},
        {"agent": "similarity", "method": "cluster", "title": "相似性聚类"},
        {"agent": "ranking", "method": "initial", "title": "初排"},
        {"agent": "reflection", "method": "run", "title": "多源核验与审稿（可多轮）"},
        {"agent": "evolution", "method": "run", "title": "定向演化（可多轮）"},
        {"agent": "ranking", "method": "final", "title": "证据融合与锦标赛重排"},
        {"agent": "meta_review", "method": "run", "title": "机制解析报告"},
    ],
}


class MultiAgentSystem:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()
        self.agents = {
            "planner": PlannerAgent(self.llm), "similarity": SimilarityAgent(self.llm),
            "generation": GenerationAgent(self.llm), "ranking": RankingAgent(self.llm),
            "reflection": ReflectionAgent(self.llm), "evolution": EvolutionAgent(self.llm),
            "meta_review": MetaReviewAgent(self.llm),
        }

    @staticmethod
    def architecture() -> dict:
        arch = dict(ARCHITECTURE)
        agents = []
        for a in ARCHITECTURE["agents"]:
            cls = {"planner": PlannerAgent, "similarity": SimilarityAgent, "generation": GenerationAgent,
                   "ranking": RankingAgent, "reflection": ReflectionAgent, "evolution": EvolutionAgent,
                   "meta_review": MetaReviewAgent}[a["id"]]
            agents.append({**a, "role": cls.role, "tools": cls.tools})
        arch["agents"] = agents
        arch["tools"] = [{"name": t.name, "label": t.label, "category": t.category, "description": t.description}
                         for t in TOOLS.values()]
        return arch

    def run(self, query: str, on_event: Callable[[dict], None] | None = None, options: dict | None = None,
            view: KGView | None = None, save: bool = False) -> dict:
        options = dict(options or {})
        ctx = RunContext(view=view or KGView(get_kg()), on_event=on_event, options=options)
        bb = Blackboard(query=query)
        report = ExecutionReport()
        t0 = time.time()
        METRICS.start_run()
        ctx.emit("run_start", None, query=query, options=options)

        def stage(agent_id: str, method: str, title: str, **kw) -> None:
            agent = self.agents[agent_id]
            ctx.emit("agent_start", agent.name, label=agent.label, title=title, method=method)
            ts = time.time()
            status, err_msg = "ok", None
            try:
                getattr(agent, method)(bb, ctx, **kw)
            except Exception as e:
                status, err_msg = "failed", f"{type(e).__name__}: {e}"
                ctx.emit("error", agent.name, message=err_msg)
            dur = time.time() - ts
            report.record(StageTelemetry(agent=agent.name, method=method, title=title, latency_s=dur, status=status, error=err_msg))
            ctx.emit("agent_end", agent.name, label=agent.label, title=title, latency=round(dur, 2))

        try:
            stage("planner", "run", "问题解析与规划")
            if not bb.drug.get("seen"):
                stage("similarity", "generalize", "泛化推断")
            stage("generation", "run", "候选通路生成")
            if bb.hypotheses:
                stage("similarity", "cluster", "相似性聚类")
                stage("ranking", "initial", "初排")
                if options.get("use_reflection", True):
                    rounds = int(options.get("rounds", 2))
                    for r in range(1, rounds + 1):
                        stage("reflection", "run", f"多源核验与审稿（第{r}轮）", round_no=r)
                        stage("evolution", "run", f"定向演化（第{r}轮）", last_round=(r == rounds))
                        if not EvolutionAgent.has_pending(bb):
                            break
                stage("ranking", "final", "证据融合与锦标赛重排")
                stage("meta_review", "run", "机制解析报告")
            elapsed = time.time() - t0
            result = build_result(bb, ctx, elapsed, report=report)
            METRICS.finish_run("mas", elapsed, error=report.failed_stages > 0)
            ctx.emit("final", None, result={k: v for k, v in result.items() if k != "trace"})
            result["trace"] = ctx.trace
            if save:
                save_run({k: v for k, v in result.items() if k != "trace"})
            return result
        except Exception:
            METRICS.finish_run("mas", time.time() - t0, error=True)
            raise


def path_view(h, rank: int) -> dict:
    return {"rank": rank, "hid": h.hid, "drug": h.drug, "via_herb": h.via_herb, "ingredient": h.ingredient,
            "target": h.target, "disease": h.disease, "evidence": {**h.evidence, "chain": evidence_chain(h.evidence)},
            "support": {k: v for k, v in h.support.items()}, "features": h.features,
            "scores": {k: round(float(v), 4) for k, v in h.scores.items()}, "origin": h.origin,
            "verdict": h.verdict, "critique": h.critique, "history": h.history,
            "explanation": h.explanation or template_explanation(h)}


def build_result(bb: Blackboard, ctx: RunContext, elapsed: float, report: ExecutionReport | None = None) -> dict:
    hids = bb.final.get("hids") or []
    final = [bb.get(h) for h in hids if bb.get(h)]
    if not final:  # 未经元评审（如消融或异常）时直接取当前排序
        final = [h for h in sorted(bb.hypotheses, key=lambda h: -h.scores.get("final", -99))
                 if h.verdict not in ("reject", "superseded")][:8]
    paths = [path_view(h, i + 1) for i, h in enumerate(final)]
    # 评测用完整排序：最终通路在前，其余按生成得分
    seen, ranked = set(), []
    for p in paths:
        k = (p["ingredient"]["id"], p["target"]["id"], p["disease"]["id"])
        seen.add(k)
        ranked.append({"mol_id": k[0], "target_id": k[1], "disease_id": k[2]})
    for r in bb.ranked_all:
        k = (r["mol_id"], r["target_id"], r["disease_id"])
        if k not in seen:
            seen.add(k)
            ranked.append(r)
    return to_jsonable({
        "query": bb.query, "drug": bb.drug, "thinking_mode": bb.thinking_mode, "plan": bb.plan,
        "answer": {"summary": bb.final.get("summary", ""), "confidence": bb.final.get("confidence", ""),
                   "confidence_reason": bb.final.get("confidence_reason", ""),
                   "limitations": bb.final.get("limitations", ""),
                   "grounding": bb.final.get("grounding", {}), "paths": paths},
        "prior": bb.prior, "generalization": bb.generalization, "clusters": bb.clusters, "synergy": bb.synergy,
        "bio": {k: v for k, v in bb.bio.items() if k not in ("gene2terms", "degree")}, "reviews": bb.reviews, "evolution_log": bb.evolution_log, "memory_hits": bb.memory_hits,
        "ranked_all": ranked[:100], "n_candidates": 0 if bb.candidates is None else int(len(bb.candidates)),
        "usage": ctx.usage.to_dict(), "tool_stats": ctx.tool_stats,
        "execution": report.to_dict() if report is not None else {}, "latency_s": round(elapsed, 2),
    })
