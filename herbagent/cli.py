"""Unified CLI for HerbAgent.

Commands
--------
    herbagent serve [--host 127.0.0.1] [--port 8000] [--offline] [--no-browser]
    herbagent analyze "<query>" [--thinking auto|fast|standard|slow] [--engine mas|react] [--json]
    herbagent mcp [--offline]
    herbagent info
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser

from . import __version__


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .tools import http_cache

    if args.offline:
        http_cache.OFFLINE = True
    url = f"http://{args.host}:{args.port}"
    print(f"\n  HerbAgent v{__version__} Web Studio")
    print(f"  URL:  {url}  {'[OFFLINE CACHE MODE]' if args.offline else ''}")
    print(f"  Docs: {url}/docs\n")
    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.5), webbrowser.open(url)),
            daemon=True,
        ).start()
    uvicorn.run("herbagent.server.app:app", host=args.host, port=args.port, log_level="warning")


def _cmd_analyze(args: argparse.Namespace) -> None:
    from .orchestrator import MultiAgentSystem
    from .tools import http_cache

    if args.offline:
        http_cache.OFFLINE = True

    if args.engine == "react":
        from .baselines.react_agent import ReActAgent

        result = ReActAgent().run(args.query)
    else:
        result = MultiAgentSystem().run(args.query, options={"thinking": args.thinking})

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    ans = result.get("answer", {})
    print(f"\nQuery: {result.get('query')}")
    print(f"Summary: {ans.get('summary', '')}\n")
    for p in ans.get("paths", []):
        print(
            f"  [{p['rank']}] {p['drug']} -> {p['ingredient']['name']} "
            f"-> {p['target']['symbol']} -> {p['disease']['name']} "
            f"({p['evidence'].get('chain', '')})"
        )
        print(f"      {p['explanation']}")
    usage = result.get("usage", {})
    print(
        f"\nLatency: {result.get('latency_s')}s | LLM Calls: {usage.get('calls', 0)} "
        f"| Est. Cost: ${usage.get('cost_usd', 0):.4f}\n"
    )


def _cmd_mcp(args: argparse.Namespace) -> None:
    from .mcp_server import run_mcp

    run_mcp(offline=args.offline)


def _cmd_repurpose(args: argparse.Namespace) -> None:
    from .algorithms.repurposing import repurpose_for_disease

    res = repurpose_for_disease(args.disease, top_k=args.top_k)
    if args.json or not res.get("found"):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    d = res["disease"]
    print(f"\nDisease: {d['name']} ({d['en']}) · {res['n_disease_targets']} human targets")
    print(f"Screened {res['n_screened_herbs']} herbs ({res['n_matched_herbs']} matched):\n")
    for i, c in enumerate(res["candidates"], 1):
        bridges = ", ".join(f"{b['ingredient']}→{b['target']}" for b in c["bridges"][:3])
        print(
            f"  {i:2d}. {c['herb_name']} ({c['category']}) | score={c['repurposing_score']:.3f} "
            f"| overlap={c['overlap_targets']}/{c['disease_targets']} | FDR={c['padj']:.2e}"
        )
        print(f"      Top bridges: {bridges}")
    print()


def _cmd_synergy(args: argparse.Namespace) -> None:
    from .algorithms.combination_synergy import analyze_pair_synergy

    res = analyze_pair_synergy(args.drug_a, args.drug_b)
    if args.json or not res.get("found"):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    m = res["metrics"]
    print(f"\nPair Synergy: {res['drug_a']['name']} + {res['drug_b']['name']}")
    print(f"  Regime: {res['regime']} — {res['regime_label']}")
    print(
        f"  s_AB={m['separation_s_ab']} | Target Jaccard={m['target_jaccard']} "
        f"| Shared Targets={m['shared_targets']} | Shared Diseases={m['shared_diseases']}"
    )
    if res["top_synergistic_diseases"]:
        top_d = ", ".join(f"{x['disease']}({x['complementary_targets']}t)" for x in res["top_synergistic_diseases"][:5])
        print(f"  Top Convergent Diseases: {top_d}\n")


def _cmd_info(_: argparse.Namespace) -> None:
    from .config import LLM_BASE_URL, LLM_MODEL
    from .kg.graph import get_kg
    from .tools import TOOLS

    kg = get_kg()
    print(
        json.dumps(
            {
                "name": "HerbAgent",
                "version": __version__,
                "model": LLM_MODEL,
                "base_url": LLM_BASE_URL,
                "tools": len(TOOLS),
                "kg": kg.stats(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="herbagent",
        description="HerbAgent: Multi-Agent AI Co-Scientist for Polypharmacology & MoA Discovery",
    )
    parser.add_argument("-v", "--version", action="version", version=f"herbagent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the HerbAgent FastAPI Web Studio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--offline", action="store_true", help="Read external APIs from cache only")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_serve.set_defaults(func=_cmd_serve)

    p_an = sub.add_parser("analyze", help="Analyze a formula, herb, or compound from CLI")
    p_an.add_argument("query", help="Natural-language mechanism query")
    p_an.add_argument("--thinking", choices=["auto", "fast", "standard", "slow"], default="auto")
    p_an.add_argument("--engine", choices=["mas", "react"], default="mas")
    p_an.add_argument("--offline", action="store_true")
    p_an.add_argument("--json", action="store_true", help="Print full JSON result")
    p_an.set_defaults(func=_cmd_analyze)

    p_mcp = sub.add_parser("mcp", help="Run the HerbAgent MCP stdio server")
    p_mcp.add_argument("--offline", action="store_true")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_rep = sub.add_parser("repurpose", help="Reverse screen herbs/compounds for a target disease (zero-API-key)")
    p_rep.add_argument("disease", help="Disease name (CN or EN)")
    p_rep.add_argument("--top-k", type=int, default=10)
    p_rep.add_argument("--json", action="store_true")
    p_rep.set_defaults(func=_cmd_repurpose)

    p_syn = sub.add_parser("synergy", help="Analyze network separation (s_AB) & synergy for a drug pair")
    p_syn.add_argument("drug_a", help="First herb, formula, or compound")
    p_syn.add_argument("drug_b", help="Second herb, formula, or compound")
    p_syn.add_argument("--json", action="store_true")
    p_syn.set_defaults(func=_cmd_synergy)

    p_info = sub.add_parser("info", help="Print KG scale, tool count, and active model config")
    p_info.set_defaults(func=_cmd_info)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
