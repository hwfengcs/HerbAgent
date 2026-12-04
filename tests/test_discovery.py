"""Tests for Reverse Disease Repurposing & Network Combination Synergy (s_AB)."""
import json

from fastapi.testclient import TestClient

from herbagent.algorithms.combination_synergy import analyze_pair_synergy
from herbagent.algorithms.repurposing import repurpose_for_disease
from herbagent.mcp_server import HerbAgentMCPServer
from herbagent.server.app import app


def test_reverse_repurposing_diabetes():
    res = repurpose_for_disease("糖尿病", top_k=8)
    assert res["found"] is True
    assert res["n_disease_targets"] > 0
    assert len(res["candidates"]) == 8
    top = res["candidates"][0]
    assert 0.0 <= top["padj"] <= 1.0
    assert top["repurposing_score"] > 0.0
    assert top["bridges"]

    missing = repurpose_for_disease("不存在的疾病xyz123")
    assert missing["found"] is False


def test_combination_synergy_network_separation():
    res = analyze_pair_synergy("人参", "丹参")
    assert res["found"] is True
    assert res["drug_a"]["name"] == "人参" and res["drug_b"]["name"] == "丹参"
    assert res["metrics"]["shared_targets"] > 0
    assert res["metrics"]["shared_diseases"] > 0
    assert res["regime"] in {"complementary_synergy", "overlapping_potentiation", "independent_modules"}
    assert res["top_synergistic_diseases"]

    missing = analyze_pair_synergy("人参", "不存在的药xyz")
    assert missing["found"] is False


def test_discovery_api_and_mcp_endpoints():
    client = TestClient(app)
    r1 = client.get("/api/repurpose", params={"disease": "哮喘", "top_k": 5})
    assert r1.status_code == 200 and r1.json()["found"] and len(r1.json()["candidates"]) == 5

    r2 = client.post("/api/synergy", json={"drug_a": "黄芪", "drug_b": "当归"})
    assert r2.status_code == 200 and r2.json()["found"]

    srv = HerbAgentMCPServer(offline=True)
    m1 = srv.handle(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "repurpose_for_disease", "arguments": {"disease": "糖尿病", "top_k": 3}},
        }
    )
    assert not m1["result"]["isError"]
    assert len(json.loads(m1["result"]["content"][0]["text"])["candidates"]) == 3

    m2 = srv.handle(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "analyze_pair_synergy", "arguments": {"drug_a": "人参", "drug_b": "丹参"}},
        }
    )
    assert not m2["result"]["isError"]
    assert json.loads(m2["result"]["content"][0]["text"])["found"] is True
