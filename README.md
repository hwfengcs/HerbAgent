<div align="center">

<img src="assets/banner.svg" alt="HerbAgent Banner" width="100%"/>

<br/><br/>

[![CI](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.5.0-0f766e.svg)](https://github.com/hwfengcs/HerbAgent/releases/tag/v0.5.0)
[![License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-20%20Tools%20Ready-4338ca.svg)](docs/tools_and_mcp.md)
[![Tests](https://img.shields.io/badge/Offline%20Tests-36%20Passed-16a34a.svg)](tests/)

**English** | [简体中文](README_ZH.md)

<h3>Multi-Agent AI Co-Scientist for Polypharmacology &amp; Drug Discovery</h3>

<p>
  Discover, debate, evolve, and verify 4-hop causal mechanisms (<code>Drug → Active Compound → Human Target → Disease</code>),<br/>
  run <b>zero-API-key</b> reverse disease repurposing &amp; network combination synergy (<i>s<sub>AB</sub></i>),<br/>
  and close the self-improvement loop with <b>PUCT MCTS+PRM</b>, <b>RLVR/GRPO</b>, and <b>LinUCB adaptive compute routing</b>.
</p>

<p>
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-web-studio-showcase">Web Studio</a> ·
  <a href="#-algorithmic--systems-innovations">Algorithms &amp; RLVR</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-native-mcp-server">MCP Server</a> ·
  <a href="#-benchmarks--scaling">Benchmarks</a> ·
  <a href="docs/agent_algorithms.md">Deep-Dive Docs</a>
</p>

</div>

---

<table>
  <tr>
    <td align="center" width="25%"><h3>94,951</h3><sub>In-Memory KG Edges<br/>Zero DB Setup</sub></td>
    <td align="center" width="25%"><h3>+22.17 pp</h3><sub>Ref-Precision@8 vs. ReAct<br/>(71.56% vs. 49.39%)</sub></td>
    <td align="center" width="25%"><h3>97.6%</h3><sub>LinUCB Router vs. Oracle<br/>Adaptive Test-Time Compute</sub></td>
    <td align="center" width="25%"><h3>20 Tools</h3><sub>Native MCP Server<br/>Claude · Cursor · OpenCode</sub></td>
  </tr>
</table>

---

## ✨ Why HerbAgent?

Multi-component therapeutics (polyherbal formulations, botanical drugs, natural-product libraries) act via **multi-compound → multi-target → multi-pathway** synergy that breaks single-target screening — while standalone LLMs hallucinate unverified mechanisms (**4.1% KG verifiability** for Pure LLM).

**HerbAgent** replaces brittle prompt chains with a **bi-directional polypharmacology engine** backed by formal probabilistic fusion, tree search, verifiable RL, and production observability:

- **Forward MoA Discovery (7-Agent Generate–Debate–Evolve)**: `Planner` · `Similarity` · `Generation` · `Ranking` · `Reflection` · `Evolution` · `Meta-Review` collaborate over a shared Blackboard & SSE event bus with **17 KG / Bioinformatics / Literature tools**.
- **Zero-API-Key Discovery Lab (Sub-Second, Local KG)**: Run **Reverse Disease Repurposing** (hypergeometric target enrichment + BH FDR across 504 herbs & 14,315 compounds) and **Combination Synergy** (Menche–Cheng PPI separation $s_{AB}$) with zero external keys.
- **Test-Time Scaling & Agentic RLVR**: Includes **Budgeted PUCT MCTS + Step-Level PRM**, **Verifiable Outcome/Process Reward Model**, **GRPO/DPO trajectory export** (TRL / verl ready), and an online **LinUCB Contextual Bandit** compute router.
- **Provider-Agnostic & MCP-Native**: Plug into **DeepSeek, OpenAI, Qwen, OpenRouter, vLLM, or Ollama**, or expose all **20 tools** via `herbagent mcp` to Claude Desktop, Cursor, and OpenCode.

---

## 🖥️ Web Studio Showcase

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui_home.png" alt="HerbAgent Analysis Workbench"/>
      <p align="center"><b>Analysis Workbench</b><br/><sub>Natural-language MoA discovery with entity autocomplete &amp; 8 real-run replay demos</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_discovery.png" alt="Zero-API-Key Discovery Lab"/>
      <p align="center"><b>Discovery Lab (Zero-API-Key)</b><br/><sub>Sub-second reverse disease repurposing (BH FDR) &amp; Menche–Cheng <i>s<sub>AB</sub></i> synergy</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_demo_huoxiang.png" alt="Zero-Shot Formula Discovery & Live Trace"/>
      <p align="center"><b>Zero-Shot Formula Discovery</b><br/><sub>Live SSE collaboration trace, formula decomposition &amp; Sankey pathway flow</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_architecture.png" alt="Animated Multi-Agent Architecture"/>
      <p align="center"><b>Interactive Architecture Replay</b><br/><sub>7-agent circular Generate–Debate–Evolve workflow with live tool-call particles</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_evaluation.png" alt="Open Benchmark Dashboard"/>
      <p align="center"><b>Open Benchmark Dashboard</b><br/><sub>Multi-system comparison, per-scenario breakdown, 61-drug ablations &amp; LLM-Judge</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_graph.png" alt="Interactive Knowledge Atlas"/>
      <p align="center"><b>Interactive Knowledge Atlas</b><br/><sub>Explore 504 herbs, 14,315 compounds, 4,968 targets &amp; 1,416 diseases in-memory</sub></p>
    </td>
  </tr>
</table>

---

## 🏗️ Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="HerbAgent v0.5 Architecture" width="100%"/>
</p>

---

## 🧠 Algorithmic & Systems Innovations

Every claim in HerbAgent is backed by modular, unit-tested implementations (`docs/agent_algorithms.md` covers all equations and design trade-offs):

| Layer | Module | Algorithm / Engineering Design |
|---|---|---|
| **Test-Time Scaling** | `algorithms/mcts_planner.py` | **Budgeted PUCT MCTS + Step-Level PRM** — scales exploration smoothly over $N \in [16, 256]$ rollouts on the 4-hop causal MDP. |
| **Agentic RLVR** | `rl/reward.py` · `rl/trajectory.py` | **Verifiable Outcome/Process Reward Model**, **GRPO** group-relative advantages, and TRL/verl-ready **DPO preference pair** mining from reflection/evolution logs. |
| **Compute Routing** | `rl/bandit_router.py` | **Disjoint LinUCB Contextual Bandit** — learns optimal `fast / standard / slow` compute allocation online (**97.6% of Oracle reward**). |
| **Uncertainty Fusion** | `algorithms/belief_fusion.py` | **Dempster–Shafer Multi-Modal Belief Fusion** — outputs calibrated `[belief, plausibility]` bounds & inter-modality conflict $K$. |
| **Rank Aggregation** | `algorithms/tournament.py` | **Bradley–Terry MLE + RRF + Submodular MMR** — aggregates heterogeneous signals while preventing hub-compound collapse. |
| **Network Medicine** | `algorithms/network_synergy.py` · `repurposing.py` · `combination_synergy.py` | **Personalized PageRank (PPR) & MCSI**, **Reverse Disease Repurposing (Hypergeometric BH FDR)**, and **Menche–Cheng Separation ($s_{AB}$)**. |
| **Grounding Audit** | `algorithms/grounding.py` | **Deterministic Claim Auditor** — verifies entity coverage & PMID provenance, catches hallucinations, and binds inline `[KG:...]` / `[PMID:...]` badges. |
| **Eval & Runtime** | `evals/harness.py` · `engine/` | Unbiased **`Pass@k`**, **ECE / Brier**, **Paired Permutation Tests**, 6-class **Failure Taxonomy**, **`ContextBudgeter`**, **`ParallelToolExecutor`**, **`CircuitBreaker`**, and **Prometheus `/metrics`**. |

---

## 🚀 Quick Start

### 1. Local Install (30 seconds)

```bash
git clone https://github.com/hwfengcs/HerbAgent.git
cd HerbAgent

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Instant Zero-API-Key Discovery (no LLM key needed!)
herbagent repurpose "糖尿病" --top-k 5
herbagent synergy "人参" "丹参"
herbagent serve --offline          # Web Studio at http://127.0.0.1:8000

# Enable live multi-agent LLM discovery (DeepSeek / OpenAI / Qwen / OpenRouter / Ollama)
cp .env.example .env               # Fill in LLM_API_KEY
herbagent serve
```

### 2. Docker Compose

```bash
cp .env.example .env
docker compose up --build          # Studio: :8000 | OpenAPI: /docs | Metrics: /metrics
```

<details>
<summary><b>Python SDK, CLI &amp; Offline Verification Commands</b></summary>

```python
from herbagent import MultiAgentSystem
from herbagent.algorithms import analyze_pair_synergy, repurpose_for_disease

# 1. Zero-API-Key reverse repurposing & combination synergy
repurposed = repurpose_for_disease("糖尿病", top_k=5)
synergy = analyze_pair_synergy("人参", "丹参")

# 2. Full 7-agent MoA discovery
mas = MultiAgentSystem()
result = mas.run("藿香正气丸的作用机制是什么？")
for p in result["answer"]["paths"]:
    print(f"[{p['rank']}] {p['drug']} → {p['ingredient']['name']} → {p['target']['symbol']} → {p['disease']['name']}")
    print("    ", p["explanation"])
```

```bash
# CLI analysis & system telemetry
herbagent analyze "丹参发挥药效的物质基础和作用靶点是什么？" --thinking auto
herbagent info

# Reproduce MCTS test-time scaling & LinUCB routing curves
python scripts/eval_scaling_and_calibration.py

# Run all 36 offline tests (core, RL/MCTS, algorithms, discovery, FastAPI & MCP)
pytest -v
```

</details>

---

## 🔌 Native MCP Server

Connect **HerbAgent**'s **20 pharmacology & discovery tools** directly to **Claude Desktop**, **Cursor**, or **OpenCode**:

```json
{
  "mcpServers": {
    "herbagent": {
      "command": "herbagent",
      "args": ["mcp"],
      "env": {
        "LLM_API_KEY": "sk-your-api-key",
        "LLM_BASE_URL": "https://api.deepseek.com",
        "LLM_MODEL": "deepseek-chat"
      }
    }
  }
}
```

> Use `"args": ["mcp", "--offline"]` to run all KG, Bioinformatics, Reverse Repurposing, and $s_{AB}$ Synergy tools locally without an LLM key. See [docs/tools_and_mcp.md](docs/tools_and_mcp.md).

---

## 📊 Benchmarks & Scaling

### 1. End-to-End 4-Hop Mechanism Benchmark (220 Disjoint Drugs · 500 Pathways)

| System | Ref-Precision@8 | Path-Hit@8 | MRR@8 | Compound Hit@8 | Target Hit@8 | Disease Hit@8 | KG Verifiability | Avg Latency | Cost / Drug |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HerbAgent (MAS)** | **71.56%** | **4.80%** | **0.0172** | **46.80%** | **36.20%** | **32.80%** | **89.09%** | 52.2s | $0.0137 |
| ReAct (Single Agent) | 49.39% | 1.20% | 0.0037 | 36.20% | 21.60% | 18.80% | 85.91% | 25.4s | $0.0086 |
| KG-Heuristic (No LLM) | 57.33% | 2.60% | 0.0057 | 32.20% | 18.40% | 20.00% | 82.27% | 0.1s | $0.0000 |
| Pure LLM (No Tools) | 2.78% | 0.00% | 0.0000 | 18.00% | 11.00% | 6.80% | 4.09% | 25.4s | $0.0055 |

### 2. Test-Time Compute Scaling & LinUCB Routing (`scripts/eval_scaling_and_calibration.py`)

<table>
  <tr>
    <td width="50%" valign="top">
      <b>PUCT MCTS + PRM Scaling</b>
      <table>
        <tr><th>Simulations (<i>N</i>)</th><th align="right">Mean Top-8 Value</th><th align="right">Unique Paths</th></tr>
        <tr><td>16</td><td align="right">0.1024</td><td align="right">1.1</td></tr>
        <tr><td>32</td><td align="right">0.3055</td><td align="right">3.3</td></tr>
        <tr><td>64</td><td align="right">0.7132</td><td align="right">10.0</td></tr>
        <tr><td>128</td><td align="right">0.7398</td><td align="right">20.5</td></tr>
        <tr><td><b>256</b></td><td align="right"><b>0.7498</b></td><td align="right"><b>39.3</b></td></tr>
      </table>
    </td>
    <td width="50%" valign="top">
      <b>LinUCB Adaptive Compute Router (300 steps)</b>
      <table>
        <tr><th>Routing Policy</th><th align="right">Mean Reward</th><th align="right">% Oracle</th></tr>
        <tr><td>Always-Slow</td><td align="right">0.5323</td><td align="right">81.5%</td></tr>
        <tr><td>Always-Fast</td><td align="right">0.6049</td><td align="right">92.6%</td></tr>
        <tr><td><b>LinUCB Bandit (Ours)</b></td><td align="right"><b>0.6378</b></td><td align="right"><b>97.6%</b></td></tr>
        <tr><td>Oracle Upper Bound</td><td align="right">0.6533</td><td align="right">100.0%</td></tr>
      </table>
    </td>
  </tr>
</table>

<details>
<summary><b>Ablation Highlights &amp; Scientific Transparency Notes</b></summary>

- **61-Drug Stratified Ablation**: Removing Reflection & Evolution drops Ref-Precision@8 by **−17.3 pp** (`71.40% → 54.10%`); removing Literature Verification drops it by **−14.4 pp** (`→ 56.97%`).
- **Transparency**: Reference pools are weakly supervised via KG topology and Europe PMC/PubMed co-occurrence (not clinical efficacy ground truth). In blind LLM-as-a-Judge scoring (60 drugs), ReAct scored higher on narrative fluency (`4.30/5` vs `3.94/5`) while HerbAgent led Ref-Precision@8 by **+22.17 pp** — directly motivating our v0.3–v0.5 deterministic citation auditor. Full tables in [docs/benchmarks.md](docs/benchmarks.md).

</details>

---

## 📁 Project Structure

<details>
<summary><b>Click to expand repository layout</b></summary>

```text
HerbAgent/
├── herbagent/
│   ├── algorithms/      # PUCT MCTS+PRM, DST belief fusion, Bradley-Terry/RRF/MMR, PPR, repurposing & s_AB
│   ├── rl/              # RLVR verifiable reward model, GRPO/DPO trajectory exporter & LinUCB compute router
│   ├── evals/           # Pass@k, ECE/Brier calibration, paired permutation tests & 6-class failure taxonomy
│   ├── engine/          # ContextBudgeter, ParallelToolExecutor, DAG telemetry, CircuitBreaker & /metrics
│   ├── agents/          # 7 specialized agents, Blackboard state, prompts & scoring
│   ├── kg/              # In-memory polypharmacology KG (94,951 edges), masked views & entity linker
│   ├── tools/           # 17 KG, Bioinformatics & Literature tools + rate-limited SQLite HTTP cache
│   ├── baselines/       # ReAct single-agent, Pure LLM, and KG-Heuristic baselines
│   ├── server/          # FastAPI SSE + Sync server, Prometheus /metrics & KG Explorer API
│   ├── mcp_server.py    # Native Model Context Protocol (MCP) JSON-RPC 2.0 server (20 tools)
│   └── cli.py           # Unified CLI (serve / analyze / repurpose / synergy / mcp / info)
├── frontend/            # Zero-build Web Studio (Workbench · Discovery Lab · Architecture · Benchmarks · KG)
├── data/                # Pre-built KG Parquet tables, 500-pathway benchmark & 8 recorded real-run demos
├── experiments/results/ # Benchmark metrics, ablations & LLM-as-a-Judge summaries
├── scripts/             # Reproducible KG build, ranker calibration, eval & scaling scripts
├── tests/               # 36 fully offline pytest tests
└── docs/                # Agent algorithms deep-dive, architecture, tools/MCP & benchmark reports
```

</details>

---

## 🗺️ Roadmap

- [x] **v0.2** — 7-agent Generate–Debate–Evolve engine, 17 tools, multi-provider LLM router, MCP server, Docker & CI
- [x] **v0.3** — Dempster–Shafer belief fusion, Bradley–Terry/RRF + Submodular MMR, PPR synergy, citation auditor & `/metrics`
- [x] **v0.4** — Bi-directional **Discovery Lab** (zero-API-key reverse repurposing + Menche–Cheng $s_{AB}$ synergy) & 20 MCP tools
- [x] **v0.5** — **Agentic RLVR & Test-Time Scaling**: PUCT MCTS+PRM, GRPO/DPO exporter, LinUCB router, `ContextBudgeter` & Eval Harness
- [ ] **v0.6** — 3D structure-based validation plugin (AutoDock Vina / DiffDock / Boltz-2) & LINCS L1000 perturbation grounding

---

## ⭐ Star History & Citation

<div align="center">
  <a href="https://star-history.com/#hwfengcs/HerbAgent&Date">
    <img src="https://api.star-history.com/svg?repos=hwfengcs/HerbAgent&type=Date" alt="Star History Chart" width="680"/>
  </a>
</div>

<br/>

Released under the [Apache 2.0 License](LICENSE). Contributions are warmly welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

```bibtex
@software{herbagent2026,
  title  = {HerbAgent: Multi-Agent AI Co-Scientist for Polypharmacology and Drug Discovery},
  author = {HerbAgent Contributors},
  year   = {2026},
  url    = {https://github.com/hwfengcs/HerbAgent}
}
```

> **Research Disclaimer**: HerbAgent is intended strictly for computational pharmacology research and hypothesis generation. Outputs do not constitute medical advice, clinical diagnosis, or prescribing guidance.
