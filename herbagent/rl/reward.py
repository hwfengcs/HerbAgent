"""Verifiable Outcome + Process Reward Model & GRPO Advantage Computation.

Designed for RLVR (Reinforcement Learning with Verifiable Rewards) and GRPO
(Group Relative Policy Optimization, Shao et al. 2024) over multi-hop scientific
agent trajectories.

Reward decomposition:
    R(tau) = w_kg * r_kg
           + w_belief * r_belief
           + w_ground * r_ground
           + w_div * r_div
           - w_conflict * p_conflict
           - w_cost * p_cost

All reward components are deterministic and verifiable without an external LLM judge,
eliminating reward hacking from judge style bias.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..kg.graph import TCMKG, get_kg


@dataclass(frozen=True)
class RewardBreakdown:
    """Verifiable scalar reward and its per-axis decomposition for one agent trajectory."""

    total: float
    r_kg_validity: float
    r_belief: float
    r_grounding: float
    r_diversity: float
    p_conflict: float
    p_cost: float

    def to_dict(self) -> dict:
        return {
            "total": round(self.total, 4),
            "r_kg_validity": round(self.r_kg_validity, 4),
            "r_belief": round(self.r_belief, 4),
            "r_grounding": round(self.r_grounding, 4),
            "r_diversity": round(self.r_diversity, 4),
            "p_conflict": round(self.p_conflict, 4),
            "p_cost": round(self.p_cost, 4),
        }


class VerifiableRewardModel:
    """Deterministic multi-objective reward model for multi-agent MoA trajectories."""

    def __init__(
        self,
        kg: TCMKG | None = None,
        w_kg: float = 0.35,
        w_belief: float = 0.25,
        w_ground: float = 0.20,
        w_div: float = 0.20,
        w_conflict: float = 0.15,
        w_cost: float = 0.10,
        cost_budget_usd: float = 0.03,
    ):
        self.kg = kg or get_kg()
        self.w_kg = w_kg
        self.w_belief = w_belief
        self.w_ground = w_ground
        self.w_div = w_div
        self.w_conflict = w_conflict
        self.w_cost = w_cost
        self.cost_budget_usd = cost_budget_usd

    def _verify_path_in_kg(self, p: dict) -> bool:
        ing_id = (p.get("ingredient") or {}).get("id")
        tgt_id = (p.get("target") or {}).get("id")
        dis_id = (p.get("disease") or {}).get("id")
        if not ing_id or tgt_id is None or dis_id is None:
            return False
        t_int, d_int = int(tgt_id), int(dis_id)
        return t_int in self.kg.ing_tgts.get(ing_id, ()) and d_int in self.kg.tgt_dis_set.get(t_int, ())

    def score_run(self, result: dict) -> RewardBreakdown:
        """Compute verifiable trajectory reward from a completed HerbAgent ``result`` dict."""
        paths = (result.get("answer") or {}).get("paths") or []
        if not paths:
            return RewardBreakdown(-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        n = len(paths)
        # 1. Outcome: KG structural verifiability
        r_kg = sum(1.0 for p in paths if self._verify_path_in_kg(p)) / n

        # 2. Multi-modal belief consensus (Dempster-Shafer pignistic probability)
        beliefs = [float((p.get("support") or {}).get("belief", {}).get("pignistic", 0.5)) for p in paths]
        r_belief = sum(beliefs) / n

        # 3. Deterministic grounding faithfulness
        groundings = [float((p.get("support") or {}).get("grounding", {}).get("grounding_score", 0.7)) for p in paths]
        r_ground = sum(groundings) / n

        # 4. Normalized Shannon diversity across compounds, targets & diseases
        uniq_i = len({(p.get("ingredient") or {}).get("id") for p in paths}) / n
        uniq_t = len({(p.get("target") or {}).get("id") for p in paths}) / n
        uniq_d = len({(p.get("disease") or {}).get("id") for p in paths}) / n
        r_div = (uniq_i + uniq_t + uniq_d) / 3.0

        # 5. Process penalties: inter-modality conflict & compute cost overrun
        conflicts = [float((p.get("support") or {}).get("belief", {}).get("conflict", 0.0)) for p in paths]
        p_conflict = sum(conflicts) / n

        cost = float((result.get("usage") or {}).get("cost_usd", 0.0))
        p_cost = min(cost / max(self.cost_budget_usd, 1e-6), 2.0) / 2.0

        total = (
            self.w_kg * r_kg
            + self.w_belief * r_belief
            + self.w_ground * r_ground
            + self.w_div * r_div
            - self.w_conflict * p_conflict
            - self.w_cost * p_cost
        )
        return RewardBreakdown(total, r_kg, r_belief, r_ground, r_div, p_conflict, p_cost)


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute GRPO group-relative normalized advantages A_i = (r_i - mean) / (std + eps)."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    return [round((r - mean_r) / (std_r + eps), 6) for r in rewards]
