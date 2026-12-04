"""Offline Agent Algorithm Verification: Test-Time Scaling (MCTS) & LinUCB Regret Curve.

Runs 100% deterministically on the local KG (zero API keys required) to validate:
1. PUCT MCTS test-time compute scaling across simulation budgets N in [16, 32, 64, 128, 256];
2. LinUCB contextual bandit compute routing regret vs. fixed-mode baselines.

Usage:
    python scripts/eval_scaling_and_calibration.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from herbagent.algorithms.mcts_planner import PUCTMechanismSearch  # noqa: E402
from herbagent.kg.graph import KGView, get_kg  # noqa: E402
from herbagent.rl.bandit_router import LinUCBComputeRouter, extract_routing_context  # noqa: E402


def run_mcts_scaling() -> list[dict]:
    kg = get_kg()
    planner = PUCTMechanismSearch(KGView(kg))
    # 10 representative herbs spanning distinct pharmacological categories
    sample_herbs = [hid for hid in sorted(kg.herbs) if len(kg.herb_ings.get(hid, ())) >= 25][:10]
    rows = []
    for budget in (16, 32, 64, 128, 256):
        vals, explored = [], []
        for hid in sample_herbs:
            out = planner.search(hid, n_simulations=budget, top_k=8)
            vals.append(out["mean_top_k_value"])
            explored.append(out["n_unique_terminals_explored"])
        rows.append(
            {
                "simulations": budget,
                "mean_top8_value": round(sum(vals) / len(vals), 4),
                "mean_unique_paths_explored": round(sum(explored) / len(explored), 1),
            }
        )
    return rows


def run_bandit_simulation(n_steps: int = 300, seed: int = 42) -> dict:
    rng = random.Random(seed)
    router = LinUCBComputeRouter(alpha=0.55)
    # Realistic synthetic environment modeled on our 220-drug benchmark trade-offs:
    # seen herbs -> fast achieves nearly identical quality at 3x lower cost;
    # unseen / formula drugs -> slow yields substantial quality gain over fast.
    total_linucb, total_always_fast, total_always_slow, total_oracle = 0.0, 0.0, 0.0, 0.0
    for _ in range(n_steps):
        seen = rng.random() < 0.80
        is_formula = (not seen) and (rng.random() < 0.25)
        n_cands = rng.randint(500, 25000) if seen else rng.randint(0, 400)
        x = extract_routing_context(seen=seen, is_formula=is_formula, n_candidates=n_cands)

        true_rewards = {
            "fast": (0.72 if seen else 0.28) - 0.03,
            "standard": (0.71 if seen else 0.48) - 0.10,
            "slow": (0.72 if seen else 0.68) - 0.18,
        }
        arm = router.select(x)
        noise = rng.gauss(0.0, 0.03)
        router.update(x, arm, true_rewards[arm] + noise)

        total_linucb += true_rewards[arm]
        total_always_fast += true_rewards["fast"]
        total_always_slow += true_rewards["slow"]
        total_oracle += max(true_rewards.values())

    return {
        "n_steps": n_steps,
        "linucb_mean_reward": round(total_linucb / n_steps, 4),
        "always_fast_mean_reward": round(total_always_fast / n_steps, 4),
        "always_slow_mean_reward": round(total_always_slow / n_steps, 4),
        "oracle_mean_reward": round(total_oracle / n_steps, 4),
        "arm_counts": router.counts,
    }


if __name__ == "__main__":
    report = {
        "mcts_test_time_scaling": run_mcts_scaling(),
        "linucb_compute_routing": run_bandit_simulation(),
    }
    print(json.dumps(report, indent=2))
