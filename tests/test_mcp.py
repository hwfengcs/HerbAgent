"""Unit tests for HerbAgent's Model Context Protocol (MCP) JSON-RPC 2.0 server."""
import json

from herbagent.mcp_server import PROTOCOL_VERSION, HerbAgentMCPServer


def test_mcp_initialize_and_catalog():
    srv = HerbAgentMCPServer(offline=True)
    init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert init["result"]["serverInfo"]["name"] == "herbagent"

    tools = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tools}
    assert len(tools) == 20  # 17 registered tools + analyze_mechanism + repurpose + synergy
    assert {
        "search_entity",
        "find_mechanism_paths",
        "enrichment_analysis",
        "analyze_mechanism",
        "repurpose_for_disease",
        "analyze_pair_synergy",
    } <= names

    resources = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})["result"]["resources"]
    uris = {r["uri"] for r in resources}
    assert {"herbagent://kg/stats", "herbagent://architecture"} == uris


def test_mcp_tool_call_and_resource_read():
    srv = HerbAgentMCPServer(offline=True)
    resp = srv.handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "search_entity", "arguments": {"query": "人参", "entity_type": "herb"}},
        }
    )
    assert not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["results"] and payload["results"][0]["name"] == "人参"

    res = srv.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "herbagent://kg/stats"},
        }
    )
    stats = json.loads(res["result"]["contents"][0]["text"])
    assert stats["herbs"] == 504

    unknown = srv.handle({"jsonrpc": "2.0", "id": 6, "method": "unknown/method"})
    assert unknown["error"]["code"] == -32601

    notif = srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None
