# Contributing to HerbAgent

Thank you for your interest in contributing to **HerbAgent**! We welcome contributions across multi-agent reasoning, computational pharmacology, bioinformatics tool integrations, benchmarks, and frontend visualization.

## Development Setup

```bash
git clone https://github.com/hwfengcs/HerbAgent.git
cd HerbAgent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests & Lint

All unit, API, and MCP tests run **fully offline** (no LLM API key or external internet access required):

```bash
ruff check herbagent tests
pytest -v
```

## Contribution Workflow

1. Fork the repository and create a feature branch (`git checkout -b feat/my-tool`).
2. Keep changes modular and add offline tests for new agents, tools, or endpoints.
3. Run `ruff check herbagent tests` and `pytest -v` before opening a Pull Request.
4. Clearly describe the scientific or engineering motivation in your PR description.

## Adding a New Scientific Tool

Tools live in `herbagent/tools/` (`kg_tools.py`, `bio_tools.py`, `lit_tools.py`) and register via `@register(...)`. Every registered tool is automatically available to:
- The Multi-Agent Orchestrator
- The ReAct baseline
- The native **MCP Server** (`herbagent mcp`)
- The Web Studio Architecture Explorer
