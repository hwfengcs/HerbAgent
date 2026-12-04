# Benchmark & Evaluation Report

All results are computed by `scripts/09_evaluate.py` over the standardized 4-hop polypharmacology test set (`data/dataset/test.jsonl`, **500 sampled reference pathways across 220 disjoint drugs**). Every system produces up to Top-8 pathways per drug.

## 1. Dataset Splits (Drug-Disjoint)

| Split | Drugs | Reference Pathways | Purpose |
|---|---:|---:|---|
| Train | 226 | 1,165 | Logistic-regression ranker weight calibration & exemplar memory |
| Dev | 23 | 84 | Weight selection & diversity constraint tuning |
| Test | 220 | 500 | Final evaluation (179 seen herbs, 39 masked unseen herbs, 2 multi-herb formulas) |

> **Scientific Transparency Note**: Reference pools are constructed via weak supervision combining KG connectivity, drug-likeness, network convergence, and PubMed/Europe PMC abstract co-occurrence. Metrics reflect weakly supervised mechanistic alignment rather than clinical efficacy ground truth.

## 2. End-to-End Main Benchmark (220 Drugs / 500 Pathways)

| System | Ref-Precision@8 | Path-Hit@8 | MRR@8 | Compound Hit@8 | Target Hit@8 | Disease Hit@8 | KG Verifiability | Avg Latency | Avg Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HerbAgent (MAS)** | **71.56%** | **4.80%** | **0.0172** | **46.80%** | **36.20%** | **32.80%** | **89.09%** | 52.2s | $0.0137 |
| ReAct (Single Agent) | 49.39% | 1.20% | 0.0037 | 36.20% | 21.60% | 18.80% | 85.91% | 25.4s | $0.0086 |
| KG-Heuristic (No LLM) | 57.33% | 2.60% | 0.0057 | 32.20% | 18.40% | 20.00% | 82.27% | 0.1s | $0.0000 |
| Pure LLM (No Tools) | 2.78% | 0.00% | 0.0000 | 18.00% | 11.00% | 6.80% | 4.09% | 25.4s | $0.0055 |

HerbAgent outperforms ReAct by **+22.17 percentage points** on Ref-Precision@8 and achieves **4× higher exact 4-hop Path-Hit@8** using the identical LLM backbone and 17-tool registry.

## 3. Breakdown by Generalization Scenario

| Scenario | HerbAgent Ref-Prec@8 | ReAct Ref-Prec@8 | HerbAgent KG Verifiability | ReAct KG Verifiability |
|---|---:|---:|---:|---:|
| Seen Herbs (179 drugs) | **79.36%** | 55.61% | **100.00%** | 92.46% |
| Masked Unseen Herbs (39 drugs) | **34.29%** | 22.12% | 38.46% | **55.13%** |
| Multi-Herb Formulas (2 drugs) | **100.00%** | 25.00% | **100.00%** | **100.00%** |

## 4. Ablation Study (61-Drug Stratified Subset)

| Variant | Ref-Precision@8 | Path-Hit@8 | KG Verifiability | Avg Latency |
|---|---:|---:|---:|---:|
| **Full HerbAgent** | **71.40%** | 4.23% | 89.75% | 52.0s |
| w/o Reflection & Evolution | 54.10% (-17.3pp) | 4.23% | 89.14% | 13.4s |
| w/o Literature Verification | 56.97% (-14.4pp) | 4.23% | 87.09% | 52.7s |
| w/o Bio Enrichment / PPI | 68.94% (-2.5pp) | 4.93% | 88.11% | 51.6s |
| w/o LLM Priors | 69.26% (-2.1pp) | 2.82% | 90.25% | 50.4s |
| w/o Tournament Rerank | 70.58% (-0.8pp) | 4.93% | 88.73% | 55.0s |
| All-Fast Mode (No Thinking) | 71.72% (+0.3pp) | 4.93% | 86.89% | 16.6s |

The Reflection/Evolution loop (+17.3pp) and Literature Verification (+14.4pp) are the primary drivers of mechanistic precision.

## 5. Blind LLM-as-a-Judge Evaluation & Known Limitations

Across 60 stratified drugs (position-swapped pairwise + 4-dimension rubric, 1–5 scale):

| System | Faithfulness | Plausibility | Completeness | Clarity | Mean |
|---|---:|---:|---:|---:|---:|
| ReAct | 3.78 | **4.50** | **4.25** | **4.67** | **4.30** |
| HerbAgent (MAS) | 3.33 | 3.72 | 4.13 | 4.57 | 3.94 |
| KG-Heuristic | **4.03** | 3.55 | 2.75 | 3.82 | 3.54 |
| Pure LLM | 1.42 | 3.37 | 3.45 | 4.30 | 3.13 |

**Why ReAct scored higher on narrative judging**: The blind judge prompt receives truncated explanation snippets without raw KEGG/PPI tool outputs, penalizing HerbAgent when it cites exact literature counts or PPI degrees not shown in the judge's context window. Binding sentence-level inline citations directly to verifiable evidence payloads is a top priority on our v0.3 roadmap.
