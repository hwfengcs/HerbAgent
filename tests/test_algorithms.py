"""Unit tests for HerbAgent v0.3.0 scientific algorithms and execution engine."""
from types import SimpleNamespace

import pandas as pd
import pytest

from herbagent.algorithms.belief_fusion import MassFunction, combine_masses, fuse_hypothesis_evidence
from herbagent.algorithms.grounding import audit_pathway_explanation, bind_inline_citations
from herbagent.algorithms.network_synergy import compute_drug_synergy
from herbagent.algorithms.tournament import bradley_terry_mle, reciprocal_rank_fusion, submodular_mmr_select
from herbagent.engine.dag import CircuitBreaker, ExecutionReport, StageTelemetry
from herbagent.engine.observability import MetricsRegistry


def _make_hyp(hid: str, mol: str, tgt: int, dis: int, score: float = 1.0, lit_it=10, lit_ty=15, verdict="keep"):
    return SimpleNamespace(
        hid=hid,
        drug="丹参",
        ingredient={"id": mol, "name": f"Comp-{mol}", "en": f"comp_{mol}"},
        target={"id": tgt, "symbol": f"GENE{tgt}", "name": f"Target {tgt}", "cn": f"靶点{tgt}"},
        disease={"id": dis, "name": f"Disease-{dis}", "en": f"disease_{dis}", "system": f"Sys-{dis % 3}"},
        evidence={"herb_ingredient": "E1", "ingredient_target": "E4", "target_disease": "E2"},
        kg_score=score,
        verdict=verdict,
        support={
            "lit_it": lit_it,
            "lit_ty": lit_ty,
            "papers_it": [{"pmid": "12345678"}],
            "papers_ty": [{"pmid": "87654321"}],
            "kegg": ["PI3K-Akt signaling pathway"],
            "ppi_degree": 12,
        },
    )


def test_dempster_shafer_consensus_and_conflict():
    strong = _make_hyp("H1", "M1", 1, 1, score=3.0, lit_it=50, lit_ty=80, verdict="keep")
    weak = _make_hyp("H2", "M2", 2, 2, score=-1.0, lit_it=0, lit_ty=0, verdict="reject")

    b_strong = fuse_hypothesis_evidence(strong)
    b_weak = fuse_hypothesis_evidence(weak)

    assert b_strong.belief > b_weak.belief
    assert b_strong.expected_probability > 0.75
    assert b_weak.disbelief > b_strong.disbelief
    assert b_strong.belief <= b_strong.expected_probability <= b_strong.plausibility

    # Extreme contradiction should produce high conflict without crashing
    contradict = combine_masses([MassFunction(0.95, 0.0, 0.05), MassFunction(0.0, 0.95, 0.05)])
    assert contradict.conflict > 0.85


def test_bradley_terry_and_rrf():
    items = ["H1", "H2", "H3", "H4"]
    comparisons = [("H1", "H2"), ("H1", "H3"), ("H1", "H4"), ("H2", "H3"), ("H2", "H4"), ("H3", "H4")]
    bt = bradley_terry_mle(items, comparisons)
    assert bt["H1"] > bt["H2"] > bt["H3"] > bt["H4"]

    rrf = reciprocal_rank_fusion([["H1", "H2", "H3"], ["H2", "H1", "H3"]], weights=[0.7, 0.3], k=10)
    assert rrf["H1"] > rrf["H2"] > rrf["H3"]


def test_submodular_mmr_diversity():
    # Two near-duplicate high-scoring hypotheses sharing ingredient/target + two diverse ones
    cands = [
        _make_hyp("H1", "M1", 10, 100, score=5.0),
        _make_hyp("H2", "M1", 10, 101, score=4.95),
        _make_hyp("H3", "M2", 20, 200, score=4.80),
        _make_hyp("H4", "M3", 30, 300, score=4.70),
    ]
    picked = submodular_mmr_select(
        cands,
        relevance_fn=lambda h: h.kg_score,
        k=3,
        lambda_rel=0.70,
        hard_caps={"ingredient": 2, "target": 1, "disease": 2},
    )
    ids = [h.hid for h in picked]
    assert ids[0] == "H1"
    assert "H2" not in ids  # Suppressed by target cap & MMR overlap penalty
    assert set(ids) == {"H1", "H3", "H4"}


def test_network_synergy_ppr_and_mcsi():
    df = pd.DataFrame(
        [
            {"mol_id": "M1", "target_id": 1, "disease_id": 10},
            {"mol_id": "M2", "target_id": 1, "disease_id": 10},
            {"mol_id": "M3", "target_id": 1, "disease_id": 11},
            {"mol_id": "M2", "target_id": 2, "disease_id": 11},
            {"mol_id": "M4", "target_id": 3, "disease_id": 12},
        ]
    )
    prof = compute_drug_synergy(df, target_symbols={1: "PTGS2", 2: "TNF", 3: "IL6"})
    assert prof.n_compounds == 4 and prof.n_targets == 3 and prof.n_diseases == 3
    assert 0.0 < prof.mcsi <= 1.0
    assert prof.target_ppr[1] >= prof.target_ppr[3]
    assert prof.top_synergy_targets[0]["symbol"] == "PTGS2"


def test_grounding_audit_and_citation_binding():
    h = _make_hyp("H1", "M1", 7, 99)
    good_text = "Comp-M1 modulates GENE7 to treat Disease-99 (PMID: 12345678)."
    audit_ok = audit_pathway_explanation(h, good_text)
    assert audit_ok.grounding_score == 1.0
    assert audit_ok.verified_pmids == ["12345678"]
    assert not audit_ok.unverified_pmids

    bound = bind_inline_citations(good_text, audit_ok)
    assert "[KG:E1→E4→E2]" in bound and "[PMID:12345678]" in bound

    hallucinated = "Comp-M1 affects GENE7 (PMID: 99999999)."
    audit_bad = audit_pathway_explanation(h, hallucinated)
    assert audit_bad.unverified_pmids == ["99999999"]
    assert "disease" in audit_bad.missing_entities
    assert audit_bad.grounding_score < 0.6


def test_dag_report_circuit_breaker_and_prometheus_metrics():
    rep = ExecutionReport()
    rep.record(StageTelemetry("planner", "run", "Plan", 0.12, "ok"))
    rep.record(StageTelemetry("reflection", "run", "Review", 0.45, "failed", "timeout"))
    assert rep.failed_stages == 1
    assert rep.to_dict()["n_stages"] == 2

    cb = CircuitBreaker(failure_threshold=2, reset_timeout_s=60.0)
    for _ in range(2):
        with pytest.raises(ValueError):
            cb.call(lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert cb.is_open
    with pytest.raises(RuntimeError):
        cb.call(lambda: 42)

    reg = MetricsRegistry()
    reg.inc_http("GET", "/health", 200)
    reg.start_run()
    reg.finish_run("mas", 1.25, error=False)
    prom = reg.render_prometheus(kg_stats={"herbs": 504})
    assert 'herbagent_runs_total{engine="mas"} 1' in prom
    assert 'herbagent_kg_entities{type="herbs"} 504' in prom
