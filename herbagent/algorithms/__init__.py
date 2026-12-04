"""Core scientific reasoning algorithms for HerbAgent.

- ``belief_fusion``: Dempster-Shafer multi-modal evidence fusion & uncertainty calibration
- ``tournament``: Reciprocal Rank Fusion (RRF), Bradley-Terry MLE, and Submodular MMR selection
- ``network_synergy``: Personalized PageRank (PPR) & Multi-Component Synergy Index (MCSI)
- ``grounding``: Deterministic evidence claim auditor & structured inline citation binder
"""
from .belief_fusion import EvidenceBelief, fuse_hypothesis_evidence
from .combination_synergy import analyze_pair_synergy
from .grounding import GroundingAudit, audit_pathway_explanation, bind_inline_citations
from .mcts_planner import PUCTMechanismSearch, StepProcessRewardModel
from .network_synergy import SynergyProfile, compute_drug_synergy
from .repurposing import RepurposingCandidate, repurpose_for_disease
from .tournament import bradley_terry_mle, reciprocal_rank_fusion, submodular_mmr_select

__all__ = [
    "EvidenceBelief",
    "fuse_hypothesis_evidence",
    "analyze_pair_synergy",
    "GroundingAudit",
    "audit_pathway_explanation",
    "bind_inline_citations",
    "PUCTMechanismSearch",
    "StepProcessRewardModel",
    "SynergyProfile",
    "compute_drug_synergy",
    "RepurposingCandidate",
    "repurpose_for_disease",
    "bradley_terry_mle",
    "reciprocal_rank_fusion",
    "submodular_mmr_select",
]
