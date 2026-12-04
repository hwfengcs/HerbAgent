"""Contextual Bandit (LinUCB) Adaptive Test-Time Compute Router.

Replaces static heuristic thinking-mode rules with an online Disjoint LinUCB
contextual bandit (Li et al., WWW 2010) over 3 compute arms:
    arms = ("fast", "standard", "slow")

Context vector x in R^d encodes query & graph complexity:
    x = [1.0, is_seen, is_formula, log_candidates, target_entropy, mcsi]

Selection rule:
    a_t = argmax_a [ theta_a^T x + alpha * sqrt(x^T A_a^{-1} x) ]

where A_a = I_d + sum x x^T and theta_a = A_a^{-1} b_a. Learns the optimal
Quality - lambda * Cost frontier online and persists parameters to JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ARMS = ("fast", "standard", "slow")
CONTEXT_DIM = 6


def extract_routing_context(
    seen: bool,
    is_formula: bool = False,
    n_candidates: int = 0,
    target_entropy: float = 0.5,
    mcsi: float = 0.5,
) -> np.ndarray:
    """Map query & KG topology statistics into a normalized R^6 feature vector."""
    log_c = min(math.log1p(max(n_candidates, 0)) / math.log1p(50000), 1.0)
    return np.array(
        [
            1.0,
            1.0 if seen else 0.0,
            1.0 if is_formula else 0.0,
            log_c,
            max(0.0, min(1.0, float(target_entropy))),
            max(0.0, min(1.0, float(mcsi))),
        ],
        dtype=float,
    )


class LinUCBComputeRouter:
    """Disjoint LinUCB contextual bandit for adaptive reasoning-effort selection."""

    def __init__(self, arms: tuple[str, ...] = ARMS, dim: int = CONTEXT_DIM, alpha: float = 0.65, ridge: float = 1.0):
        self.arms = arms
        self.dim = dim
        self.alpha = alpha
        self.ridge = ridge
        self.A: dict[str, np.ndarray] = {a: ridge * np.eye(dim, dtype=float) for a in arms}
        self.b: dict[str, np.ndarray] = {a: np.zeros(dim, dtype=float) for a in arms}
        self.counts: dict[str, int] = {a: 0 for a in arms}

    def score_arms(self, x: np.ndarray) -> dict[str, dict[str, float]]:
        """Return expected reward, UCB bonus, and total UCB score per arm."""
        vec = np.asarray(x, dtype=float).reshape(self.dim)
        out: dict[str, dict[str, float]] = {}
        for arm in self.arms:
            A_inv = np.linalg.inv(self.A[arm])
            theta = A_inv @ self.b[arm]
            mean = float(theta @ vec)
            bonus = float(self.alpha * math.sqrt(max(float(vec @ A_inv @ vec), 0.0)))
            out[arm] = {"mean": round(mean, 5), "ucb_bonus": round(bonus, 5), "ucb": round(mean + bonus, 5)}
        return out

    def select(self, x: np.ndarray) -> str:
        """Pick the arm maximizing the LinUCB upper confidence bound."""
        scores = self.score_arms(x)
        return max(self.arms, key=lambda a: scores[a]["ucb"])

    def update(self, x: np.ndarray, arm: str, reward: float) -> None:
        """Online Ridge update for observed (context, arm, reward)."""
        if arm not in self.A:
            raise ValueError(f"Unknown arm: {arm}")
        vec = np.asarray(x, dtype=float).reshape(self.dim)
        self.A[arm] += np.outer(vec, vec)
        self.b[arm] += float(reward) * vec
        self.counts[arm] += 1

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arms": list(self.arms),
            "dim": self.dim,
            "alpha": self.alpha,
            "ridge": self.ridge,
            "counts": self.counts,
            "A": {a: self.A[a].tolist() for a in self.arms},
            "b": {a: self.b[a].tolist() for a in self.arms},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LinUCBComputeRouter:
        data = json.loads(path.read_text(encoding="utf-8"))
        router = cls(
            arms=tuple(data["arms"]),
            dim=int(data["dim"]),
            alpha=float(data["alpha"]),
            ridge=float(data["ridge"]),
        )
        router.counts = {a: int(data["counts"][a]) for a in router.arms}
        router.A = {a: np.array(data["A"][a], dtype=float) for a in router.arms}
        router.b = {a: np.array(data["b"][a], dtype=float) for a in router.arms}
        return router
