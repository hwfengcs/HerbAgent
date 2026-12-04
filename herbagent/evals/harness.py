"""Rigorous statistical evaluation harness for scientific multi-agent systems.

Implements:
1. ``pass_at_k``: unbiased Codex estimator 1 - C(n-c, k) / C(n, k) for multi-rollout reliability.
2. ``expected_calibration_error`` (ECE) & ``brier_score``: probability calibration of
   Dempster-Shafer belief predictions against binary correctness labels.
3. ``bootstrap_ci`` & ``paired_permutation_test``: distribution-free 95% confidence
   intervals and two-sided exact/Monte-Carlo significance tests between two agent systems.
4. ``classify_failures``: automated failure-mode taxonomy for systematic error analysis.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k given ``n`` rollouts and ``c`` correct rollouts."""
    if n <= 0 or k <= 0:
        return 0.0
    k = min(k, n)
    if n - c < k:
        return 1.0
    return round(1.0 - math.comb(n - c, k) / math.comb(n, k), 6)


def expected_calibration_error(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over ``n_bins`` uniform confidence bins."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def brier_score(probs: list[float], labels: list[int]) -> float:
    """Mean squared probability error (lower is better)."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    return round(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs), 6)


def bootstrap_ci(values: list[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Non-parametric percentile bootstrap confidence interval for the sample mean."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2) * n_resamples))
    hi_idx = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return (round(means[lo_idx], 6), round(means[hi_idx], 6))


def paired_permutation_test(
    scores_a: list[float],
    scores_b: list[float],
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict:
    """Two-sided paired permutation test comparing System A vs System B on identical queries."""
    if not scores_a or len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    observed = sum(diffs) / n
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm_mean = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(perm_mean) >= abs(observed) - 1e-12:
            extreme += 1
    p_value = (extreme + 1) / (n_permutations + 1)
    return {
        "n": n,
        "mean_diff": round(observed, 6),
        "p_value": round(p_value, 6),
        "significant_005": p_value < 0.05,
    }


@dataclass
class FailureTaxonomy:
    """Structured failure-mode breakdown across a batch of agent runs."""

    total_runs: int
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "total_runs": self.total_runs,
            "counts": self.counts,
            "rates": {k: round(v / max(self.total_runs, 1), 4) for k, v in self.counts.items()},
        }


def classify_failures(results: list[dict]) -> FailureTaxonomy:
    """Categorize agent runs into actionable engineering failure modes."""
    counts: Counter[str] = Counter()
    for r in results:
        paths = (r.get("answer") or {}).get("paths") or []
        if not paths:
            counts["empty_output"] += 1
            continue
        if not (r.get("drug") or {}).get("seen") and not r.get("generalization"):
            counts["entity_linking_miss"] += 1

        # Hub collapse: >50% of returned pathways share a single compound
        mol_counts = Counter((p.get("ingredient") or {}).get("id") for p in paths)
        if mol_counts and mol_counts.most_common(1)[0][1] / len(paths) > 0.5:
            counts["hub_collapse"] += 1

        # Citation hallucination: any pathway flagged with unverified PMIDs
        if any((p.get("support") or {}).get("grounding", {}).get("unverified_pmids") for p in paths):
            counts["citation_hallucination"] += 1

        # High modality conflict
        if any(float((p.get("support") or {}).get("belief", {}).get("conflict", 0.0)) > 0.5 for p in paths):
            counts["high_evidence_conflict"] += 1

        if (r.get("execution") or {}).get("failed_stages", 0) > 0:
            counts["stage_runtime_error"] += 1

    return FailureTaxonomy(total_runs=len(results), counts=dict(counts))
