"""Offline unit & integration tests for HerbAgent core (FakeLLM + offline cache)."""
import json
from pathlib import Path

import pytest

from herbagent.tools import http_cache

http_cache.OFFLINE = True

from herbagent.agents import prompts  # noqa: E402
from herbagent.evaluation import Evaluator  # noqa: E402
from herbagent.kg.graph import KGView, get_kg, score_paths  # noqa: E402
from herbagent.kg.linker import EntityLinker  # noqa: E402
from herbagent.llm import Usage, parse_json  # noqa: E402
from herbagent.orchestrator import MultiAgentSystem  # noqa: E402
from herbagent.tools import TOOLS, RunContext  # noqa: E402


class FakeLLM:
    """Deterministic stub returning structured JSON by system prompt for offline workflow tests."""

    def chat_json(self, messages, mode="fast", usage=None, **_):
        sys_p, user = messages[0]["content"], messages[-1]["content"]
        if usage is not None:
            usage.calls += 1
        if sys_p == prompts.PLANNER:
            name = user.split("的")[0]
            return {"drug_mention": name, "mention_type": "herb", "disease_focus": None, "intent": "机制解析"}
        if sys_p == prompts.GENERALIZE:
            return {
                "drug_type": "herb",
                "standard_name": "测试药",
                "constituents": [
                    {"en": "quercetin", "cn": "槲皮素"},
                    {"en": "kaempferol", "cn": "山柰酚"},
                ],
                "similar_herbs": ["人参叶"],
                "efficacy": "补气",
                "pharmacology": "抗炎",
            }
        data = json.loads(user)
        if sys_p == prompts.GENERATION_PRIOR:
            return {
                "key_ingredients": [x["id"] for x in data["candidate_ingredients"][:3]],
                "disease_systems": data["disease_systems"][:2],
                "rationale": "test",
            }
        if sys_p == prompts.REFLECTION:
            hs = data["hypotheses"]
            return {
                "reviews": [
                    {
                        "hid": h["hid"],
                        "verdict": "revise" if i == 0 else "keep",
                        "weak_hop": "disease" if i == 0 else None,
                        "critique": "test",
                    }
                    for i, h in enumerate(hs)
                ],
                "overall": "test review",
            }
        if sys_p == prompts.RANKING:
            return {"ranking": [c["hid"] for c in data["candidates"]][::-1], "reasons": {}}
        if sys_p == prompts.META_REVIEW:
            return {
                "summary": "test summary",
                "paths": [{"hid": p["hid"], "explanation": "test explanation"} for p in data["final_paths"]],
                "confidence": "medium",
                "confidence_reason": "test",
                "limitations": "test",
            }
        return {}


@pytest.fixture(scope="module")
def kg():
    return get_kg()


def test_kg_loaded(kg):
    s = kg.stats()
    assert s["herbs"] == 504 and s["formulas"] == 2
    assert s["ingredient_target"] > 50000 and s["path_targets"] > 500


def test_linker_aliases(kg):
    linker = EntityLinker(KGView(kg))
    assert linker.link("藿香", types=("herb",))["name"] == "广藿香"
    assert linker.link("半夏（制）", types=("herb",))["name"] == "半夏"
    assert linker.link("Panax ginseng", types=("herb",))["name"] == "人参"
    assert linker.link("COX-2", types=("target",))["name"] == "PTGS2"


def test_masking_hides_herb_and_exclusive_ingredients(kg):
    hid = next(h for h, r in kg.herbs.items() if r["cn"] == "人参")
    view = KGView(kg, {hid})
    assert view.herb(hid) is None and not view.herb_ingredients(hid)
    assert all(not view.ingredient_visible(m) for m in view.hidden_ings)
    assert EntityLinker(view).link("人参", types=("herb",), min_score=0.85) is None


def test_candidate_paths_and_scoring(kg):
    hid = next(h for h, r in kg.herbs.items() if r["cn"] == "丹参")
    p = KGView(kg).candidate_paths({hid: 1.0})
    assert len(p) > 1000
    assert {"f_tgt_conv", "f_dis_conv", "f_druglike"} <= set(p.columns)
    s = score_paths(p)
    assert len(s) == len(p)


def test_tools_registered():
    assert len(TOOLS) == 17
    assert {t.category for t in TOOLS.values()} == {"kg", "bio", "literature"}


def test_find_paths_tool_formula():
    ctx = RunContext()
    r = ctx.call_tool("find_mechanism_paths", drug="芪参益气滴丸", top_k=5)
    assert r["found"] and len(r["paths"]) == 5
    v = ctx.call_tool(
        "verify_path",
        drug="芪参益气滴丸",
        ingredient=r["paths"][0]["ingredient"]["name"],
        target=r["paths"][0]["target"]["symbol"],
        disease=r["paths"][0]["disease"]["name"],
    )
    assert v["valid"]


def test_enrichment_offline():
    ctx = RunContext()
    r = ctx.call_tool(
        "enrichment_analysis",
        genes=["AKT1", "PIK3CA", "PIK3CG", "MTOR", "TNF", "IL6", "PTGS2"],
    )
    assert r["terms"] and r["terms"][0]["padj"] <= 1.0


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('result: {"a": [1, 2]} done') == {"a": [1, 2]}


@pytest.mark.parametrize("query", ["人参的作用机制是什么？", "测试未知药的作用机制是什么？"])
def test_orchestrator_offline(query):
    mas = MultiAgentSystem(llm=FakeLLM())
    events = []
    r = mas.run(query, on_event=events.append)
    types = {e["type"] for e in events}
    assert {"run_start", "agent_start", "agent_end", "final"} <= types
    assert not [e for e in events if e["type"] == "error"]
    paths = r["answer"]["paths"]
    assert 1 <= len(paths) <= 8
    assert all(p["explanation"] for p in paths)
    assert all("belief" in p["support"] and "grounding" in p["support"] for p in paths)
    assert r["execution"]["n_stages"] >= 5 and r["execution"]["failed_stages"] == 0
    assert "mcsi" in r["synergy"]


def test_evaluator_exact_match(kg):
    ev = Evaluator(kg)
    test_path = Path(__file__).resolve().parents[1] / "data" / "dataset" / "test.jsonl"
    rec = json.loads(test_path.read_text(encoding="utf-8").splitlines()[0])
    fake = {
        "answer": {"paths": [{"ingredient": rec["ingredient_en"], "target": rec["target"], "disease": rec["disease"]}]},
        "usage": Usage().to_dict(),
    }
    rows, drug_row = ev.evaluate_drug([rec], fake)
    assert rows[0]["path_hit@1"] == 1.0 and drug_row["validity@8"] == 1.0


@pytest.mark.parametrize("n", [0, 1, 3, 60, 220, 500])
def test_stratified_subset_size_and_reproducibility(n):
    from herbagent.dataset_utils import load_test_groups, subset_groups

    groups = load_test_groups()
    selected = subset_groups(groups, n)
    assert len(selected) == min(n, len(groups))
    assert list(selected) == list(subset_groups(groups, n))
    assert set(selected) <= set(groups)
    if n == 60:
        assert {r[0]["setting"] for r in selected.values()} == {"seen", "unseen", "formula"}
