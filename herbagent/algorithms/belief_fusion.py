"""Dempster-Shafer multi-modal evidence fusion and uncertainty quantification.

Each independent evidence modality (KG topology/tier, PubMed co-occurrence,
KEGG pathway enrichment, STRING PPI centrality, LLM peer review) is mapped to a
Basic Probability Assignment (BPA) over the binary frame of discernment
Theta = {Valid, Invalid}:

    m(Valid) = b,   m(Invalid) = d,   m(Theta) = u,   with b + d + u = 1.

Modalities are fused via Dempster's Rule of Combination, yielding:
- ``belief``: lower probability bound supported by multi-source consensus
- ``plausibility``: upper probability bound (1 - disbelief)
- ``uncertainty``: remaining epistemic ignorance (m(Theta))
- ``conflict``: normalized inter-modality conflict mass K in [0, 1)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class MassFunction:
    """Basic Probability Assignment (BPA) over {Valid, Invalid, Uncertain}."""

    belief: float
    disbelief: float
    uncertainty: float

    def __post_init__(self) -> None:
        total = self.belief + self.disbelief + self.uncertainty
        if abs(total - 1.0) > 1e-5:
            raise ValueError(f"Masses must sum to 1.0, got {total:.6f}")


@dataclass(frozen=True)
class EvidenceBelief:
    """Fused multi-modal belief state for a single 4-hop mechanistic hypothesis."""

    belief: float
    disbelief: float
    uncertainty: float
    plausibility: float
    conflict: float
    expected_probability: float  # Pignistic probability: belief + 0.5 * uncertainty
    n_modalities: int

    def to_dict(self) -> dict:
        return {
            "belief": round(self.belief, 4),
            "disbelief": round(self.disbelief, 4),
            "uncertainty": round(self.uncertainty, 4),
            "plausibility": round(self.plausibility, 4),
            "conflict": round(self.conflict, 4),
            "pignistic": round(self.expected_probability, 4),
            "n_modalities": self.n_modalities,
        }


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def combine_two(m1: MassFunction, m2: MassFunction) -> tuple[MassFunction, float]:
    """Combine two BPAs via Dempster's rule; returns (combined_mass, conflict_K)."""
    k = m1.belief * m2.disbelief + m1.disbelief * m2.belief
    if k >= 0.9999:
        # Extreme contradiction: preserve high uncertainty rather than dividing by zero
        return MassFunction(0.0, 0.0, 1.0), 0.9999
    norm = 1.0 - k
    b = (m1.belief * m2.belief + m1.belief * m2.uncertainty + m1.uncertainty * m2.belief) / norm
    d = (m1.disbelief * m2.disbelief + m1.disbelief * m2.uncertainty + m1.uncertainty * m2.disbelief) / norm
    u = (m1.uncertainty * m2.uncertainty) / norm
    # Normalize minor floating-point drift
    s = b + d + u
    return MassFunction(b / s, d / s, u / s), k


def combine_masses(masses: Iterable[MassFunction]) -> EvidenceBelief:
    """Fuse an ordered sequence of BPAs into a calibrated :class:`EvidenceBelief`."""
    items = list(masses)
    if not items:
        return EvidenceBelief(0.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0)

    cur = items[0]
    cumulative_non_conflict = 1.0
    for nxt in items[1:]:
        cur, k = combine_two(cur, nxt)
        cumulative_non_conflict *= 1.0 - k

    total_conflict = _clamp01(1.0 - cumulative_non_conflict)
    plausibility = _clamp01(1.0 - cur.disbelief)
    pignistic = _clamp01(cur.belief + 0.5 * cur.uncertainty)
    return EvidenceBelief(
        belief=_clamp01(cur.belief),
        disbelief=_clamp01(cur.disbelief),
        uncertainty=_clamp01(cur.uncertainty),
        plausibility=plausibility,
        conflict=total_conflict,
        expected_probability=pignistic,
        n_modalities=len(items),
    )


def _kg_mass(kg_score: float, evidence: dict) -> MassFunction:
    tier_reliability = {"E3": 0.78, "E2": 0.72, "E1": 0.62, "E4": 0.45, "E0": 0.25}
    rel = tier_reliability.get(evidence.get("target_disease", "E1"), 0.55)
    p = _sigmoid(kg_score / 2.5)
    b = rel * p
    d = rel * (1.0 - p) * 0.35
    u = max(0.0, 1.0 - b - d)
    return MassFunction(b, d, u)


def _literature_mass(lit_it: int | None, lit_ty: int | None) -> MassFunction:
    if lit_it is None and lit_ty is None:
        return MassFunction(0.0, 0.0, 1.0)
    s_it = min(math.log1p(max(lit_it or 0, 0)) / math.log1p(80), 1.0)
    s_ty = min(math.log1p(max(lit_ty or 0, 0)) / math.log1p(80), 1.0)
    joint = 0.5 * (s_it + s_ty)
    if (lit_it or 0) == 0 and (lit_ty or 0) == 0:
        return MassFunction(0.02, 0.32, 0.66)
    b = 0.78 * joint
    d = 0.18 * (1.0 - joint)
    return MassFunction(b, d, max(0.0, 1.0 - b - d))


def _bio_mass(kegg_terms: list | None, ppi_degree: int | None) -> MassFunction:
    has_kegg = bool(kegg_terms)
    deg = max(int(ppi_degree or 0), 0)
    if not has_kegg and deg == 0:
        return MassFunction(0.0, 0.0, 1.0)
    strength = (0.35 if has_kegg else 0.0) + 0.35 * min(deg / 12.0, 1.0)
    b = min(strength, 0.65)
    return MassFunction(b, 0.0, 1.0 - b)


def _critique_mass(verdict: str) -> MassFunction:
    if verdict == "keep":
        return MassFunction(0.55, 0.05, 0.40)
    if verdict == "revise":
        return MassFunction(0.10, 0.45, 0.45)
    if verdict == "reject":
        return MassFunction(0.02, 0.80, 0.18)
    return MassFunction(0.0, 0.0, 1.0)


def fuse_hypothesis_evidence(h) -> EvidenceBelief:
    """Compute fused Dempster-Shafer belief state from all evidence attached to ``h``."""
    sp = getattr(h, "support", {}) or {}
    masses = [
        _kg_mass(float(getattr(h, "kg_score", 0.0)), getattr(h, "evidence", {}) or {}),
        _literature_mass(sp.get("lit_it"), sp.get("lit_ty")),
        _bio_mass(sp.get("kegg"), sp.get("ppi_degree")),
        _critique_mass(getattr(h, "verdict", "pending")),
    ]
    return combine_masses(masses)
