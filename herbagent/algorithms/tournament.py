"""Principled rank aggregation and submodular diversity selection.

Algorithms
----------
1. ``reciprocal_rank_fusion`` (Cormack et al., SIGIR 2009): scale-invariant fusion
   of heterogeneous ranking signals (KG score, Dempster-Shafer belief, LLM ranking).
2. ``bradley_terry_mle`` (Hunter, Annals of Statistics 2004): iterative MM solver
   converting pairwise wins/partial orders into latent Elo-equivalent ratings.
3. ``submodular_mmr_select`` (Carbonell & Goldstein, SIGIR 1998): greedy submodular
   Maximal Marginal Relevance balancing pathway quality against multi-entity overlap
   (compound, target, disease, disease system).
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> dict[str, float]:
    """Fuse multiple ranked item-ID lists via weighted Reciprocal Rank Fusion."""
    if not rankings:
        return {}
    ws = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(ws) != len(rankings):
        raise ValueError("weights length must match rankings length")

    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, ws):
        for rank_idx, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + w / (k + rank_idx)
    return scores


def bradley_terry_mle(
    items: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    max_iter: int = 100,
    tol: float = 1e-7,
    prior_strength: float = 0.05,
) -> dict[str, float]:
    """Estimate latent Bradley-Terry strength parameters via MM iterations.

    Parameters
    ----------
    items:
        Universe of candidate IDs.
    comparisons:
        List of ``(winner_id, loser_id)`` directed wins.
    prior_strength:
        Small symmetric Dirichlet-like smoothing ensuring connectedness even when
        the tournament graph is sparse or acyclic.
    """
    unique = list(dict.fromkeys(items))
    n = len(unique)
    if n == 0:
        return {}
    if n == 1:
        return {unique[0]: 1.0}

    idx = {item: i for i, item in enumerate(unique)}
    wins = [0.0] * n
    matches: list[dict[int, float]] = [{} for _ in range(n)]

    for w_id, l_id in comparisons:
        if w_id not in idx or l_id not in idx or w_id == l_id:
            continue
        wi, li = idx[w_id], idx[l_id]
        wins[wi] += 1.0
        matches[wi][li] = matches[wi].get(li, 0.0) + 1.0
        matches[li][wi] = matches[li].get(wi, 0.0) + 1.0

    # Symmetric virtual prior prevents divergence for undefeated/winless nodes
    if prior_strength > 0:
        for i in range(n):
            wins[i] += prior_strength * (n - 1) * 0.5
            for j in range(n):
                if i != j:
                    matches[i][j] = matches[i].get(j, 0.0) + prior_strength

    p = [1.0] * n
    for _ in range(max_iter):
        p_new = list(p)
        for i in range(n):
            denom = sum(n_ij / (p[i] + p[j]) for j, n_ij in matches[i].items())
            p_new[i] = wins[i] / denom if denom > 0 else p[i]
        # Geometric mean normalization for identifiability
        log_mean = sum(math.log(max(x, 1e-12)) for x in p_new) / n
        scale = math.exp(log_mean)
        p_new = [x / scale for x in p_new]
        if max(abs(a - b) for a, b in zip(p, p_new)) < tol:
            p = p_new
            break
        p = p_new

    return {item: round(val, 6) for item, val in zip(unique, p)}


def pathway_similarity(a, b) -> float:
    """Weighted multi-entity Jaccard-like similarity between two 4-hop hypotheses."""
    sim = 0.0
    if a.ingredient["id"] == b.ingredient["id"]:
        sim += 0.35
    if a.target["id"] == b.target["id"]:
        sim += 0.40
    if a.disease["id"] == b.disease["id"]:
        sim += 0.20
    elif a.disease.get("system") and a.disease.get("system") == b.disease.get("system"):
        sim += 0.05
    return min(sim, 1.0)


def submodular_mmr_select(
    candidates: Sequence[T],
    relevance_fn: Callable[[T], float],
    k: int,
    lambda_rel: float = 0.72,
    sim_fn: Callable[[T, T], float] = pathway_similarity,
    hard_caps: dict[str, int] | None = None,
) -> list[T]:
    """Select Top-k items maximizing Maximal Marginal Relevance (MMR).

    Balances normalized relevance against worst-case similarity to already picked
    items, optionally respecting soft-relaxed entity cardinality caps.
    """
    pool = list(candidates)
    if not pool or k <= 0:
        return []

    raw_rels = [float(relevance_fn(c)) for c in pool]
    r_min, r_max = min(raw_rels), max(raw_rels)
    span = r_max - r_min
    norm_rel = {
        id(c): (r - r_min) / span if span > 1e-9 else 1.0
        for c, r in zip(pool, raw_rels)
    }

    caps = hard_caps or {"ingredient": 2, "target": 1, "disease": 2}
    picked: list[T] = []
    remaining = list(pool)

    def _within_caps(cand, scale: int) -> bool:
        if not hasattr(cand, "ingredient"):
            return True
        ci = sum(1 for x in picked if x.ingredient["id"] == cand.ingredient["id"])
        ct = sum(1 for x in picked if x.target["id"] == cand.target["id"])
        cd = sum(1 for x in picked if x.disease["id"] == cand.disease["id"])
        return (
            ci < caps.get("ingredient", 2) * scale
            and ct < caps.get("target", 1) * scale
            and cd < caps.get("disease", 2) * scale
        )

    for scale in (1, 2, 99):
        while len(picked) < k and remaining:
            eligible = [c for c in remaining if _within_caps(c, scale)]
            if not eligible:
                break
            if not picked:
                best = max(eligible, key=lambda c: norm_rel[id(c)])
            else:
                best = max(
                    eligible,
                    key=lambda c: (
                        lambda_rel * norm_rel[id(c)]
                        - (1.0 - lambda_rel) * max(sim_fn(c, p) for p in picked)
                    ),
                )
            picked.append(best)
            remaining.remove(best)
        if len(picked) >= k:
            break

    return picked
