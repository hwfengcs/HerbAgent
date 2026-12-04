"""Model Context Protocol (MCP) stdio server for HerbAgent.

Exposes HerbAgent's 17 scientific tools (Knowledge Graph, Bioinformatics, Literature)
plus the end-to-end ``analyze_mechanism`` multi-agent pipeline and KG metadata resources
over JSON-RPC 2.0 stdio, compatible with Claude Desktop, Cursor, OpenCode, and any MCP host.

Usage
-----
    herbagent mcp
    herbagent mcp --offline
"""
from __future__ import annotations

import json
import sys
from typing import Any

from . import __version__
from .algorithms.combination_synergy import analyze_pair_synergy
from .algorithms.repurposing import repurpose_for_disease
from .kg.graph import KGView, get_kg
from .orchestrator import MultiAgentSystem
from .tools import TOOLS, RunContext, http_cache

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "herbagent", "version": __version__}


class HerbAgentMCPServer:
    """Zero-extra-dependency MCP JSON-RPC 2.0 server backed by HerbAgent's tool registry."""

    def __init__(self, offline: bool = False):
        if offline:
            http_cache.OFFLINE = True
        self._ctx: RunContext | None = None

    @property
    def ctx(self) -> RunContext:
        if self._ctx is None:
            self._ctx = RunContext(view=KGView(get_kg()))
        return self._ctx

    # ------------------------------------------------------------------ Catalog
    def list_tools(self) -> list[dict[str, Any]]:
        tools = []
        for tool in TOOLS.values():
            tools.append(
                {
                    "name": tool.name,
                    "description": f"[{tool.category}] {tool.description}",
                    "inputSchema": tool.parameters,
                }
            )
        tools.append(
            {
                "name": "analyze_mechanism",
                "description": (
                    "[multi-agent] Run the full 7-agent HerbAgent pipeline to discover and verify "
                    "4-hop Drug -> Compound -> Target -> Disease mechanism pathways with citations."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language question about a formula, herb, or compound.",
                        },
                        "thinking": {
                            "type": "string",
                            "enum": ["auto", "fast", "standard", "slow"],
                            "default": "auto",
                        },
                    },
                    "required": ["query"],
                },
            }
        )
        tools.append(
            {
                "name": "repurpose_for_disease",
                "description": (
                    "[discovery] Reverse disease-centric drug repurposing: screen all 504 herbs and "
                    "14,315 compounds by hypergeometric target enrichment (BH FDR) & multi-component convergence."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "disease": {"type": "string", "description": "Disease name (CN or EN), e.g., 糖尿病 or Diabetes"},
                        "top_k": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
                    },
                    "required": ["disease"],
                },
            }
        )
        tools.append(
            {
                "name": "analyze_pair_synergy",
                "description": (
                    "[discovery] Network-based drug combination synergy & separation analysis (s_AB proximity score, "
                    "target Jaccard, shared disease modules & complementary synergy regime)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "drug_a": {"type": "string", "description": "First herb, formula, or compound"},
                        "drug_b": {"type": "string", "description": "Second herb, formula, or compound"},
                    },
                    "required": ["drug_a", "drug_b"],
                },
            }
        )
        return tools

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "herbagent://kg/stats",
                "name": "Knowledge Graph Statistics",
                "description": "Entity and edge counts of the in-memory polypharmacology knowledge graph.",
                "mimeType": "application/json",
            },
            {
                "uri": "herbagent://architecture",
                "name": "Multi-Agent Architecture Spec",
                "description": "7-agent roles, workflow topology, and 17 registered scientific tools.",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "herbagent://kg/stats":
            payload = get_kg().stats()
        elif uri == "herbagent://architecture":
            payload = MultiAgentSystem.architecture()
        else:
            raise KeyError(f"Unknown resource URI: {uri}")
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=False, indent=2),
                }
            ]
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "repurpose_for_disease":
            disease = str(args.get("disease", "")).strip()
            if not disease:
                raise ValueError("'disease' is required for repurpose_for_disease")
            output = repurpose_for_disease(disease, top_k=int(args.get("top_k", 10)))
        elif name == "analyze_pair_synergy":
            da, db = str(args.get("drug_a", "")).strip(), str(args.get("drug_b", "")).strip()
            if not da or not db:
                raise ValueError("'drug_a' and 'drug_b' are required for analyze_pair_synergy")
            output = analyze_pair_synergy(da, db)
        elif name == "analyze_mechanism":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ValueError("'query' is required for analyze_mechanism")
            thinking = str(args.get("thinking", "auto"))
            result = MultiAgentSystem().run(query, options={"thinking": thinking})
            output = {
                "query": result.get("query"),
                "drug": result.get("drug"),
                "answer": result.get("answer"),
                "usage": result.get("usage"),
                "latency_s": result.get("latency_s"),
            }
        elif name in TOOLS:
            output = self.ctx.call_tool(name, **args)
        else:
            raise KeyError(f"Unknown tool: {name}")
        return {
            "content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False, default=str)}],
            "isError": False,
        }

    # ------------------------------------------------------------------ JSON-RPC 2.0 Dispatch
    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        # Notifications have no id and expect no response
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                result = self.call_tool(params.get("name", ""), params.get("arguments"))
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                result = self.read_resource(params.get("uri", ""))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(e)},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                    "isError": True,
                },
            }

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC requests from stdin and write responses to stdout."""
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as e:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {e}"},
                }
            else:
                resp = self.handle(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def run_mcp(offline: bool = False) -> None:
    HerbAgentMCPServer(offline=offline).serve_stdio()
