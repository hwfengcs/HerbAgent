"""Polypharmacology network synergy & Personalized PageRank (PPR) analysis.

Captures the multi-component -> multi-target -> multi-pathway synergy of natural
products by constructing a drug-specific tripartite subgraph (Compounds -> Targets
-> Diseases) and computing:
1. Personalized PageRank (PPR) centrality of targets & diseases seeded from the
   active compound layer.
2. Multi-Component Synergy Index (MCSI): Shannon-entropy-weighted convergence of
   distinct bioactive compounds onto shared human targets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import pandas as pd


@dataclass(frozen=True)
class SynergyProfile:
    """Quantitative polypharmacology network topology summary for one drug run."""

    n_compounds: int
    n_targets: int
    n_diseases: int
    mcsi: float  # Multi-Component Synergy Index in [0, 1]
    target_ppr: dict[int, float]
    disease_ppr: dict[int, float]
    top_synergy_targets: list[dict]

    def to_dict(self) -> dict:
        return {
            "n_compounds": self.n_compounds,
            "n_targets": self.n_targets,
            "n_diseases": self.n_diseases,
            "mcsi": round(self.mcsi, 4),
            "top_synergy_targets": self.top_synergy_targets,
        }


def compute_drug_synergy(cands: pd.DataFrame, target_symbols: dict[int, str] | None = None) -> SynergyProfile:
    """Compute Personalized PageRank and Multi-Component Synergy Index from candidate paths."""
    if cands is None or cands.empty:
        return SynergyProfile(0, 0, 0, 0.0, {}, {}, [])

    g = nx.DiGraph()
    it_pairs = cands[["mol_id", "target_id"]].drop_duplicates()
    td_pairs = cands[["target_id", "disease_id"]].drop_duplicates()

    mols = set(it_pairs["mol_id"].astype(str))
    tgts = set(it_pairs["target_id"].astype(int))
    diss = set(td_pairs["disease_id"].astype(int))

    for row in it_pairs.itertuples(index=False):
        u, v = f"M:{row.mol_id}", f"T:{int(row.target_id)}"
        g.add_edge(u, v, weight=1.0)
        g.add_edge(v, u, weight=0.25)  # Weak reverse propagation for hub reinforcement

    for row in td_pairs.itertuples(index=False):
        u, v = f"T:{int(row.target_id)}", f"D:{int(row.disease_id)}"
        g.add_edge(u, v, weight=1.0)
        g.add_edge(v, u, weight=0.20)

    # Personalized teleportation distributed uniformly across active compounds
    personalization = {node: (1.0 / len(mols) if node.startswith("M:") else 0.0) for node in g.nodes()}
    try:
        pr = nx.pagerank(g, alpha=0.82, personalization=personalization, weight="weight", max_iter=60, tol=1e-5)
    except nx.PowerIterationFailedConvergence:
        pr = {node: 1.0 / max(len(g), 1) for node in g.nodes()}

    t_pr_raw = {t: pr.get(f"T:{t}", 0.0) for t in tgts}
    d_pr_raw = {d: pr.get(f"D:{d}", 0.0) for d in diss}

    # Min-max normalize PPR into [0, 1] for scale-free scoring integration
    t_max = max(t_pr_raw.values(), default=1.0) or 1.0
    d_max = max(d_pr_raw.values(), default=1.0) or 1.0
    target_ppr = {t: v / t_max for t, v in t_pr_raw.items()}
    disease_ppr = {d: v / d_max for d, v in d_pr_raw.items()}

    # Multi-Component Synergy Index: fraction of multi-compound targets * normalized entropy
    t_conv = it_pairs.groupby("target_id")["mol_id"].nunique()
    multi_targets = t_conv[t_conv >= 2]
    if len(multi_targets) == 0:
        mcsi = 0.0
    else:
        coverage = len(multi_targets) / max(len(tgts), 1)
        total_links = float(multi_targets.sum())
        probs = [float(c) / total_links for c in multi_targets]
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        max_ent = math.log(len(multi_targets)) if len(multi_targets) > 1 else 1.0
        norm_ent = entropy / max_ent if max_ent > 0 else 1.0
        mcsi = min(1.0, 0.55 * coverage + 0.45 * norm_ent)

    sym_map = target_symbols or {}
    ranked_targets = sorted(
        tgts,
        key=lambda t: (target_ppr.get(t, 0.0), int(t_conv.get(t, 0))),
        reverse=True,
    )[:8]
    top_synergy = [
        {
            "target_id": int(t),
            "symbol": sym_map.get(int(t), str(t)),
            "compound_convergence": int(t_conv.get(t, 0)),
            "ppr_centrality": round(target_ppr.get(t, 0.0), 4),
        }
        for t in ranked_targets
    ]

    return SynergyProfile(
        n_compounds=len(mols),
        n_targets=len(tgts),
        n_diseases=len(diss),
        mcsi=mcsi,
        target_ppr=target_ppr,
        disease_ppr=disease_ppr,
        top_synergy_targets=top_synergy,
    )
