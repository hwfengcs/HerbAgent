"""FastAPI endpoint integration tests for HerbAgent Web Studio."""
import pytest
from fastapi.testclient import TestClient

from herbagent.kg.graph import get_kg
from herbagent.server.app import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health_and_meta(client):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.headers.get("X-Request-ID")

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "herbagent_uptime_seconds" in prom.text
    assert 'herbagent_kg_entities{type="herbs"} 504' in prom.text

    m = client.get("/api/meta")
    assert m.status_code == 200
    body = m.json()
    assert body["kg"]["herbs"] == 504
    assert len(body["architecture"]["agents"]) == 7
    assert len(body["architecture"]["tools"]) == 17


def test_demos_and_eval_and_dataset(client):
    demos = client.get("/api/demos").json()["demos"]
    assert len(demos) >= 8
    first = client.get(f"/api/demos/{demos[0]['id']}").json()
    assert first["answer"]["paths"]

    ev = client.get("/api/eval").json()
    assert "mas" in ev["metrics"] and "react" in ev["metrics"]

    ds = client.get("/api/dataset?size=10").json()
    assert ds["total"] == 500 and len(ds["rows"]) == 10
    assert client.get("/download/test.jsonl").status_code == 200
    assert client.get("/download/not_allowed.txt").status_code == 404


def test_graph_explorer_and_validation(client):
    result = client.get("/api/graph").json()
    assert result["root"] == "herb:H336"
    assert 1 < len(result["nodes"]) <= 180
    assert {"herb", "ingredient", "target", "disease"} <= {n["type"] for n in result["nodes"]}
    ids = {n["id"] for n in result["nodes"]}
    kg = get_kg()
    for edge in result["links"]:
        assert {edge["source"], edge["target"]} <= ids
        source, target = edge["source"].split(":"), edge["target"].split(":")
        if edge["relation"] == "含有":
            assert target[1] in kg.herb_ings[source[1]]
        elif edge["relation"] == "作用于":
            assert int(target[1]) in kg.ing_tgts[source[1]]
        elif edge["relation"] == "关联":
            assert int(target[1]) in kg.tgt_dis_set[int(source[1])]

    res = client.get("/api/graph/search", params={"q": "人参", "kind": "herb"}).json()
    assert res["nodes"][0]["id"] == "herb:H336"
    for query, code in (("node=bad", 404), ("depth=0", 422), ("limit=999", 422), ("direction=bad", 422)):
        assert client.get(f"/api/graph?{query}").status_code == code
