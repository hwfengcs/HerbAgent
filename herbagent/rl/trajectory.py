"""Trajectory collector & DPO / GRPO preference dataset exporter (TRL / verl ready).

Turns HerbAgent's internal reflection critiques (``keep`` vs ``reject``),
evolution mutations (``mutated`` vs ``superseded``), and multi-rollout groups
into structured preference datasets for post-training smaller specialist models.
"""
from __future__ import annotations

import json
from pathlib import Path

from .reward import VerifiableRewardModel, compute_grpo_advantages


def _format_pathway_response(p: dict) -> str:
    ing = (p.get("ingredient") or {}).get("name", "")
    tgt = (p.get("target") or {}).get("symbol", "")
    dis = (p.get("disease") or {}).get("name", "")
    chain = (p.get("evidence") or {}).get("chain", "")
    exp = p.get("explanation") or ""
    return f"{p.get('drug', '')} -> {ing} -> {tgt} -> {dis} [{chain}]\n{exp}".strip()


def build_dpo_pairs_from_run(result: dict, min_margin: float = 0.05) -> list[dict]:
    """Extract DPO ``(prompt, chosen, rejected)`` preference pairs from a completed run.

    Mines two natural preference signals produced during Generate-Debate-Evolve:
    1. Final Top-K kept pathways vs. Reflection-rejected pathways;
    2. Evolution-mutated replacements vs. superseded weak pathways.
    """
    query = result.get("query", "")
    paths = (result.get("answer") or {}).get("paths") or []
    reviews = result.get("reviews") or []

    rejected_items: list[dict] = []
    for rev in reviews:
        for item in rev.get("items") or []:
            if item.get("verdict") in ("reject", "revise"):
                rejected_items.append(item)

    pairs: list[dict] = []
    if not paths or not rejected_items:
        return pairs

    for chosen in paths[:4]:
        c_score = float((chosen.get("support") or {}).get("belief", {}).get("pignistic", 0.7))
        for rej in rejected_items[:4]:
            r_score = 0.15 if rej.get("verdict") == "reject" else 0.40
            margin = c_score - r_score
            if margin < min_margin:
                continue
            pairs.append(
                {
                    "prompt": query,
                    "chosen": _format_pathway_response(chosen),
                    "rejected": f"{rej.get('path', '')}\n[Critique: {rej.get('critique', '')}]",
                    "reward_margin": round(margin, 4),
                    "source": f"reflection_{rej.get('verdict')}",
                }
            )
    return pairs


def build_grpo_group(query: str, rollout_results: list[dict], reward_model: VerifiableRewardModel | None = None) -> dict:
    """Package G multi-agent rollouts for the same query with verifiable GRPO advantages."""
    rm = reward_model or VerifiableRewardModel()
    breakdowns = [rm.score_run(r) for r in rollout_results]
    rewards = [b.total for b in breakdowns]
    advantages = compute_grpo_advantages(rewards)
    return {
        "prompt": query,
        "group_size": len(rollout_results),
        "rollouts": [
            {
                "thinking_mode": r.get("thinking_mode", "auto"),
                "n_paths": len((r.get("answer") or {}).get("paths") or []),
                "reward": b.to_dict(),
                "advantage": adv,
                "summary": (r.get("answer") or {}).get("summary", ""),
            }
            for r, b, adv in zip(rollout_results, breakdowns, advantages)
        ],
    }


def export_jsonl(records: list[dict], out_path: Path) -> int:
    """Write DPO or GRPO records to newline-delimited JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)
