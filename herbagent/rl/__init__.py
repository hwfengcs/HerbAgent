"""Agentic RL, Verifiable Reward Modeling & Contextual Compute Routing for HerbAgent.

- ``reward``: Verifiable outcome/process reward model & GRPO group-relative advantages
- ``trajectory``: DPO preference pair & GRPO rollout group exporter (TRL / verl ready)
- ``bandit_router``: LinUCB contextual bandit for adaptive test-time compute routing
"""
from .bandit_router import LinUCBComputeRouter, extract_routing_context
from .reward import RewardBreakdown, VerifiableRewardModel, compute_grpo_advantages
from .trajectory import build_dpo_pairs_from_run, build_grpo_group, export_jsonl

__all__ = [
    "LinUCBComputeRouter",
    "extract_routing_context",
    "RewardBreakdown",
    "VerifiableRewardModel",
    "compute_grpo_advantages",
    "build_dpo_pairs_from_run",
    "build_grpo_group",
    "export_jsonl",
]
