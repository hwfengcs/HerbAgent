# Agent Algorithms, RLVR & Systems Engineering Deep-Dive

This technical design document details the formal algorithms, test-time compute scaling mechanisms, self-improving RLVR pipelines, and statistical evaluation protocols implemented in **HerbAgent v0.5**.

---

## 1. Test-Time Compute Scaling via Budgeted PUCT MCTS (`herbagent/algorithms/mcts_planner.py`)

Mechanism discovery over heterogeneous biomedical graphs is formulated as a finite-horizon Markov Decision Process:

$$s_0 \;(\text{Drug}) \;\longrightarrow\; s_1 \;(\text{Active Compound}) \;\longrightarrow\; s_2 \;(\text{Human Target}) \;\longrightarrow\; s_3 \;(\text{Disease})$$

Rather than greedily committing to a single heuristic beam, `PUCTMechanismSearch` scales search quality smoothly with an explicit test-time compute budget $N \in \{16, 32, 64, 128, 256\}$:

1. **Step-Level Process Reward Model (PRM)** (`StepProcessRewardModel`): scores intermediate states before terminal expansion using compound drug-likeness + IDF specificity ($r_1$), intra-herb target convergence + disease reachability ($r_2$), and target-disease evidence tier + clinical specificity ($r_3$).
2. **PUCT Action Selection** (Silver et al., *AlphaZero*):
   $$a^* = \arg\max_{a} \left[ Q(s, a) + c_{\text{puct}} \cdot P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]$$
3. **Value Backpropagation**: terminal pathways receive smooth bounded returns $V = \sigma\big(3(0.30 r_1 + 0.35 r_2 + 0.35 r_3 - 0.5)\big)$ backpropagated through visited ancestors.

---

## 2. Multi-Modal Uncertainty Quantification (`herbagent/algorithms/belief_fusion.py`)

Scalar weighted sums hide **epistemic ignorance** and **inter-source contradictions**. HerbAgent models every evidence modality (KG topology/tier, PubMed co-occurrence, KEGG enrichment, STRING PPI, peer-review critique) as a Basic Probability Assignment (BPA) over $\Theta = \{\text{Valid}, \text{Invalid}\}$:

$$m(\text{Valid}) = b, \qquad m(\text{Invalid}) = d, \qquad m(\Theta) = u, \qquad b + d + u = 1$$

Modalities are combined via **Dempster's Rule of Combination** with explicit conflict mass:

$$K = b_1 d_2 + d_1 b_2, \qquad m_{12}(A) = \frac{1}{1 - K}\sum_{B \cap C = A} m_1(B)\, m_2(C)$$

Each hypothesis carries calibrated `[belief, plausibility]` bounds, Pignistic probability $P_{\text{bet}} = b + 0.5u$, and conflict $K$ to trigger targeted evolution or uncertainty down-weighting.

---

## 3. Tournament Aggregation & Submodular Diversity (`herbagent/algorithms/tournament.py`)

1. **Bradley–Terry MLE**: converts listwise LLM tournament orders into latent Elo-equivalent strength parameters $p_i$ via Minorization–Maximization (MM) iterations with symmetric Dirichlet smoothing.
2. **Reciprocal Rank Fusion (RRF)**: fuses heterogeneous scales (KG evidence rank, DST belief rank, Bradley–Terry rank) via $\text{RRF}(h) = \sum_m \frac{w_m}{k + \text{rank}_m(h)}$.
3. **Submodular Maximal Marginal Relevance (MMR)**: selects Top-$K$ pathways maximizing:
   $$h^* = \arg\max_{h \in \mathcal{C}\setminus S}\left[\lambda \cdot \text{Rel}(h) - (1 - \lambda)\max_{s \in S} \text{Sim}(h, s)\right]$$
   preventing hub-compound collapse (e.g., over-representing ubiquitous flavonoids like quercetin).

---

## 4. Self-Improving Agentic RL & Contextual Compute Routing (`herbagent/rl/`)

### 4.1 Verifiable Outcome + Process Reward Model (RLVR) & GRPO (`rl/reward.py`)
Every completed multi-agent trajectory $\tau$ is scored deterministically **without an LLM judge** (preventing judge style reward hacking):

$$R(\tau) = w_{\text{kg}} r_{\text{kg}} + w_{\text{bel}} r_{\text{belief}} + w_{\text{gnd}} r_{\text{ground}} + w_{\text{div}} r_{\text{div}} - w_{\text{conf}} p_{\text{conflict}} - w_{\text{cost}} p_{\text{cost}}$$

Over a group of $G$ rollouts for the same query, **GRPO group-relative advantages** are computed directly as $\hat{A}_i = (R_i - \mu_R)/(\sigma_R + \epsilon)$.

### 4.2 DPO & GRPO Dataset Export (`rl/trajectory.py`)
Mines natural preference signals produced during Generate–Debate–Evolve (`keep` vs. `reject` verdicts, `mutated` vs. `superseded` paths) into **HuggingFace TRL / verl / OpenRLHF-ready JSONL** datasets (`prompt`, `chosen`, `rejected`, `reward_margin`).

### 4.3 Contextual Bandit Adaptive Compute Router (`rl/bandit_router.py`)
Replaces static `if/else` thinking-mode heuristics with **Disjoint LinUCB** over context features $x \in \mathbb{R}^6$ (`[1, seen, is_formula, log_candidates, target_entropy, mcsi]`) and compute arms `{"fast", "standard", "slow"}`:

$$a_t = \arg\max_{a} \left(\hat{\theta}_a^\top x_t + \alpha \sqrt{x_t^\top A_a^{-1} x_t}\right)$$

In 300-step benchmark simulations (`scripts/eval_scaling_and_calibration.py`), LinUCB achieves **`0.6378` mean reward** (**97.6% of Oracle `0.6533`**), outperforming both Always-Fast (`0.6049`) and Always-Slow (`0.5323`).

---

## 5. Statistical Evaluation Harness & Failure Taxonomy (`herbagent/evals/harness.py`)

- **Unbiased Pass@k**: $1 - \binom{n-c}{k}/\binom{n}{k}$ (Chen et al., Codex).
- **Calibration**: Expected Calibration Error (ECE) & Brier Score over Dempster–Shafer belief probabilities.
- **Hypothesis Testing**: Non-parametric Bootstrap 95% CIs & two-sided **Paired Permutation Tests ($p$-values)** on identical drug sets.
- **Automated Failure-Mode Taxonomy**: classifies runs into `empty_output`, `entity_linking_miss`, `hub_collapse`, `citation_hallucination`, `high_evidence_conflict`, and `stage_runtime_error`.

---

## 6. Context Governance & Production Runtime (`herbagent/engine/`)

- **`ContextBudgeter` (`engine/context.py`)**: priority-tiered extractive compression keeping prompts strictly within token budgets while preserving high-signal PMIDs, hub genes, and low-FDR pathways.
- **`ParallelToolExecutor` (`engine/context.py`)**: bounded concurrent fan-out with per-call timeouts and retry backoff.
- **DAG Telemetry, Circuit Breaker & Prometheus `/metrics` (`engine/dag.py`, `observability.py`)**: per-stage fault isolation, sliding-failure circuit breaking, `X-Request-ID` tracing, and Prometheus exposition.
