# HerbAgent System Architecture

![HerbAgent Architecture](../assets/architecture.svg)

## 1. Problem Formulation

HerbAgent addresses **polypharmacological mechanism-of-action (MoA) discovery** for multi-component natural products and traditional formulations:

- **Input**: A natural-language query specifying a multi-herb formula, single botanical drug, or bioactive compound (optionally scoped to a target disease).
- **Output**: A ranked Top-8 set of verifiable 4-hop causal hypotheses — **`Drug → Active Compound → Human Target → Disease`** — accompanied by hop-level evidence tiers (`E0–E4`), PubMed/Europe PMC co-occurrence citations, KEGG/GO pathway enrichment, STRING PPI hub centrality, and an evidence-grounded synthesis report.
- **Zero-Shot Generalization**: Handles drugs absent from the local knowledge graph via formula decomposition, constituent inference, and PubChem CACTVS structural-fingerprint similarity transfer (SEA).

## 2. Seven-Agent Generate–Debate–Evolve Loop

All seven specialized agents coordinate via a shared **`Blackboard`** (`herbagent/agents/state.py`) and emit real-time typed events through **`RunContext`** (`herbagent/tools/base.py`):

| # | Agent | Mode | Primary Responsibility |
|---|---|---|---|
| 1 | **Planner** | Fast | Query parsing, entity linking (exact → alias → de-processing → fuzzy ≥0.85), adaptive reasoning routing, exemplar memory recall |
| 2 | **Similarity** | Slow (unseen) | Zero-shot unseen formula/herb/compound generalization, PubChem CACTVS Tanimoto ≥0.85 SEA target transfer, and candidate deduplication (Tanimoto ≥0.90) |
| 3 | **Generation** | Fast | Exhaustive KG beam search with backtracking pruning, 13-feature calibrated ranker, **Personalized PageRank (PPR) & Multi-Component Synergy Index (`MCSI`)**, and LLM priors |
| 4 | **Ranking** | Fast | **Dempster–Shafer multi-modal belief fusion**, **Bradley–Terry MLE** tournament ratings, **Reciprocal Rank Fusion (RRF)**, and **Submodular MMR** diversity selection |
| 5 | **Reflection** | Standard / Fast | KEGG/GO enrichment (hypergeometric + BH FDR), STRING v12 PPI topology, Europe PMC/PubMed co-occurrence checks, and LLM peer review (`keep` / `revise` / `reject`) |
| 6 | **Evolution** | Algorithmic | Targeted weak-hop mutation on `revise` hypotheses, elitist selection (replace only if evidence score strictly improves), and diversity-aware backfill for `reject` slots (up to 2 rounds) |
| 7 | **Meta-Review** | Fast | Evidence-faithful synthesis of Top-8 pathways, **deterministic claim & PMID grounding audit**, inline provenance badge binding (`[KG:...]` / `[PMID:...]`), and explicit limitation reporting |

## 3. Adaptive Reasoning-Effort Routing

HerbAgent automatically allocates reasoning budget by task difficulty and agent role (`herbagent/llm.py`):

- **Fast** (`thinking: disabled`): Deterministic parsing, priors, listwise reranking, round-2 critique, final report synthesis.
- **Standard** (`reasoning_effort: low`): Round-1 multi-source scientific peer review.
- **Slow** (`reasoning_effort: high`): Unseen-drug generalization and multi-herb composition reasoning.

When connected to non-reasoning OpenAI-compatible models (e.g., GPT-4o, Qwen, Ollama, vLLM), `LLMClient` automatically strips provider-specific thinking payloads while preserving structured JSON extraction and retry semantics.

## 4. Multi-Agent vs. ReAct Single-Agent

| Dimension | HerbAgent (7-Agent MAS) | ReAct Baseline (Same LLM & 17 Tools) |
|---|---|---|
| Control Flow | Structured specialization + bounded 2-round refinement loop | Free-form LLM loop, variable trajectory |
| Candidate Recall | Exhaustive KG beam search over thousands of 4-hop paths | Constrained by context window and step budget |
| Verification Rigor | Systematic literature + KEGG + PPI checks across Top-14 candidates | Ad-hoc tool selection per step |
| Zero-Shot Transfer | Dedicated Similarity agent with SEA fingerprint transfer | Pure parametric fallback |
| Auditability | Explicit hop-level evidence chains, critique verdicts, and evolution logs | Narrative text only |
