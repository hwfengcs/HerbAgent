"""Tests for v0.5.0 Agent Algorithm & RL Systems: PUCT MCTS, RLVR/GRPO, LinUCB, ContextBudgeter, Eval Harness."""
from pathlib import Path

from herbagent.algorithms.mcts_planner import PUCTMechanismSearch
from herbagent.engine.context import ContextBudgeter, ContextSection, ParallelToolExecutor, estimate_tokens
from herbagent.evals.harness import (
    bootstrap_ci,
    brier_score,
    classify_failures,
    expected_calibration_error,
    paired_permutation_test,
    pass_at_k,
)
from herbagent.kg.graph import KGView, get_kg
from herbagent.rl.bandit_router import LinUCBComputeRouter, extract_routing_context
from herbagent.rl.reward import VerifiableRewardModel, compute_grpo_advantages
from herbagent.rl.trajectory import build_dpo_pairs_from_run, build_grpo_group, export_jsonl


def test_puct_mcts_test_time_scaling():
    kg = get_kg()
    hid = next(h for h, r in kg.herbs.items() if r["cn"] == "人参")
    planner = PUCTMechanismSearch(KGView(kg))
    low = planner.search(hid, n_simulations=16, top_k=8)
    high = planner.search(hid, n_simulations=160, top_k=8)
    assert low["found"] and high["found"]
    assert high["n_unique_terminals_explored"] > low["n_unique_terminals_explored"]
    assert high["mean_top_k_value"] >= low["mean_top_k_value"]
    assert len(high["paths"]) == 8


def test_verifiable_reward_dpo_and_grpo(tmp_path: Path):
    kg = get_kg()
    hid = next(h for h, r in kg.herbs.items() if r["cn"] == "丹参")
    # Pick one real KG edge
    mol = next(m for m in kg.herb_ings[hid] if not kg.ingredients[m]["nonspecific"] and kg.ing_tgts[m] & kg.path_targets)
    tgt = next(iter(kg.ing_tgts[mol] & kg.path_targets))
    dis = next(iter(kg.tgt_dis_set[tgt]))

    good_run = {
        "query": "丹参的作用机制是什么？",
        "thinking_mode": "standard",
        "drug": {"name": "丹参", "seen": True},
        "answer": {
            "summary": "丹参通过多靶点起效。",
            "paths": [
                {
                    "drug": "丹参",
                    "ingredient": {"id": mol, "name": kg.ingredients[mol]["display"]},
                    "target": {"id": tgt, "symbol": kg.targets[tgt]["symbol"]},
                    "disease": {"id": dis, "name": kg.diseases[dis]["cn"]},
                    "evidence": {"chain": "E1→E4→E2"},
                    "support": {
                        "belief": {"pignistic": 0.85, "conflict": 0.05},
                        "grounding": {"grounding_score": 1.0, "unverified_pmids": []},
                    },
                    "explanation": "丹参有效成分作用于核心靶点。",
                }
            ],
        },
        "reviews": [{"items": [{"path": "丹参→X→Y→Z", "verdict": "reject", "critique": "无文献支持"}]}],
        "usage": {"cost_usd": 0.01},
    }
    bad_run = {"query": "丹参的作用机制是什么？", "answer": {"paths": []}, "usage": {"cost_usd": 0.02}}

    rm = VerifiableRewardModel(kg=kg)
    rb_good = rm.score_run(good_run)
    rb_bad = rm.score_run(bad_run)
    assert rb_good.r_kg_validity == 1.0
    assert rb_good.total > rb_bad.total

    advs = compute_grpo_advantages([rb_good.total, rb_bad.total])
    assert advs[0] > 0 > advs[1]

    dpo = build_dpo_pairs_from_run(good_run)
    assert len(dpo) == 1 and dpo[0]["reward_margin"] > 0.5
    written = export_jsonl(dpo, tmp_path / "dpo.jsonl")
    assert written == 1 and (tmp_path / "dpo.jsonl").exists()

    grp = build_grpo_group("丹参的作用机制是什么？", [good_run, bad_run], reward_model=rm)
    assert grp["group_size"] == 2 and grp["rollouts"][0]["advantage"] > grp["rollouts"][1]["advantage"]


def test_linucb_compute_router_learns_policy(tmp_path: Path):
    router = LinUCBComputeRouter(alpha=0.5)
    x_seen = extract_routing_context(seen=True, n_candidates=5000)
    x_unseen = extract_routing_context(seen=False, is_formula=True, n_candidates=0)
    for _ in range(40):
        router.update(x_seen, "fast", 0.90)
        router.update(x_seen, "slow", 0.50)
        router.update(x_unseen, "fast", 0.20)
        router.update(x_unseen, "slow", 0.85)
    assert router.select(x_seen) == "fast"
    assert router.select(x_unseen) == "slow"

    ckpt = tmp_path / "linucb.json"
    router.save(ckpt)
    loaded = LinUCBComputeRouter.load(ckpt)
    assert loaded.select(x_seen) == "fast" and loaded.select(x_unseen) == "slow"


def test_eval_harness_statistics_and_failure_taxonomy():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    assert 0.0 < pass_at_k(10, 3, 2) < 1.0

    probs = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    assert expected_calibration_error(probs, labels, n_bins=5) < 0.2
    assert brier_score(probs, labels) < 0.05

    lo, hi = bootstrap_ci([0.6, 0.7, 0.8, 0.9, 0.75])
    assert lo < 0.75 < hi

    perm = paired_permutation_test([0.8] * 20, [0.4] * 20, n_permutations=500)
    assert perm["significant_005"] and perm["p_value"] < 0.01

    tax = classify_failures(
        [
            {"answer": {"paths": []}},
            {
                "drug": {"seen": True},
                "answer": {
                    "paths": [
                        {
                            "ingredient": {"id": "M1"},
                            "support": {"grounding": {"unverified_pmids": ["999999"]}, "belief": {"conflict": 0.7}},
                        },
                        {
                            "ingredient": {"id": "M1"},
                            "support": {"grounding": {"unverified_pmids": []}, "belief": {"conflict": 0.1}},
                        },
                    ]
                },
                "execution": {"failed_stages": 1},
            },
        ]
    )
    assert tax.counts["empty_output"] == 1
    assert tax.counts["hub_collapse"] == 1
    assert tax.counts["citation_hallucination"] == 1
    assert tax.counts["high_evidence_conflict"] == 1
    assert tax.counts["stage_runtime_error"] == 1


def test_context_budgeter_and_parallel_executor():
    budgeter = ContextBudgeter(max_tokens=120)
    sections = [
        ContextSection("core", {"drug": "人参", "targets": ["PTGS2", "TNF"]}, priority=10, required=True),
        ContextSection("papers", [{"pmid": str(i), "title": "Long paper abstract " * 10} for i in range(20)], priority=5),
        ContextSection("debug_blob", "x" * 5000, priority=1),
    ]
    packed, stats = budgeter.assemble(sections)
    assert "core" in packed
    assert stats["used_tokens"] <= 140
    assert stats["compressed_sections"] + stats["dropped_sections"] >= 1
    assert estimate_tokens("人参作用机制 pathway") > 0

    ex = ParallelToolExecutor(max_workers=3, timeout_s=2.0, max_retries=1)
    attempts = {"b": 0}

    def flaky():
        attempts["b"] += 1
        if attempts["b"] == 1:
            raise ValueError("transient")
        return "recovered"

    res = ex.run_batch([("a", lambda: 123), ("b", flaky), ("c", lambda: (_ for _ in ()).throw(RuntimeError("fail")))])
    by_key = {r.key: r for r in res}
    assert by_key["a"].ok and by_key["a"].value == 123
    assert by_key["b"].ok and by_key["b"].value == "recovered" and by_key["b"].attempts == 2
    assert not by_key["c"].ok
