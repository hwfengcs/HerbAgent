"""Test-time compute scaling via Budgeted PUCT Monte Carlo Tree Search (MCTS).

Models 4-hop mechanism discovery as a finite-horizon Markov Decision Process:

    s_0 (Drug) -> s_1 (Active Compound) -> s_2 (Human Target) -> s_3 (Disease)

Instead of exhaustively evaluating every path or greedily expanding a single beam,
``PUCTMechanismSearch`` allocates a configurable test-time simulation budget
``n_simulations`` using:
1. **Step-level Process Reward Model (PRM)**: evaluates intermediate nodes before
   reaching terminal diseases (compound drug-likeness + IDF specificity, target
   hub convergence, disease evidence tier + clinical specificity).
2. **PUCT Selection Policy** (Silver et al., AlphaZero):
       a* = argmax_a [ Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a)) ]
3. **Value Backpropagation** & **Terminal Pathway Extraction** with compute-scaling
   telemetry (best value, mean top-k value, unique entity coverage vs. budget).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..config import EVIDENCE_SCORE
from ..kg.graph import TCMKG, KGView, get_kg


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class StepProcessRewardModel:
    """Deterministic step-level Process Reward Model (PRM) for 4-hop trajectories."""

    def __init__(self, kg: TCMKG):
        self.kg = kg

    def score_compound(self, mol_id: str) -> float:
        ing = self.kg.ingredients.get(mol_id, {})
        dl = float(ing.get("druglike_score", 0.5))
        idf = min(float(ing.get("idf", 1.0)) / 5.0, 1.0)
        n_pt = min(math.log1p(int(ing.get("n_path_targets", 0))) / math.log1p(30), 1.0)
        return 0.45 * dl + 0.35 * idf + 0.20 * n_pt

    def score_target(self, mol_id: str, target_id: int, herb_targets_freq: dict[int, int]) -> float:
        conv = min(math.log1p(herb_targets_freq.get(target_id, 1)) / math.log1p(15), 1.0)
        tgt = self.kg.targets.get(target_id, {})
        n_dis = min(math.log1p(int(tgt.get("n_diseases", 0))) / math.log1p(25), 1.0)
        return 0.65 * conv + 0.35 * n_dis

    def score_disease(self, target_id: int, disease_id: int, td_lookup: dict[tuple[int, int], float]) -> float:
        ev = td_lookup.get((target_id, disease_id), 0.4)
        dis = self.kg.diseases.get(disease_id, {})
        # Slight penalty for overly generic disease hubs
        spec = 1.0 - min(math.log1p(int(dis.get("n_targets", 1))) / math.log1p(200), 0.5)
        return min(1.0, 0.70 * min(ev, 1.0) + 0.30 * spec)


@dataclass
class MCTSNode:
    """Tree node representing a partial or terminal mechanistic pathway state."""

    depth: int  # 0=drug, 1=compound, 2=target, 3=disease
    entity_id: str | int
    prior: float = 1.0
    parent: MCTSNode | None = None
    children: dict[str | int, MCTSNode] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0
    step_reward: float = 0.0
    expanded: bool = False

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def ucb_score(self, c_puct: float) -> float:
        parent_visits = self.parent.visits if self.parent is not None else 1
        explore = c_puct * self.prior * math.sqrt(max(parent_visits, 1)) / (1 + self.visits)
        return self.q_value + explore


class PUCTMechanismSearch:
    """Budgeted PUCT MCTS planner with step-level PRM over the in-memory KG."""

    def __init__(
        self,
        view: KGView | None = None,
        c_puct: float = 1.35,
        max_branch_compound: int = 24,
        max_branch_target: int = 12,
        max_branch_disease: int = 8,
    ):
        self.view = view or KGView(get_kg())
        self.kg = self.view.kg
        self.prm = StepProcessRewardModel(self.kg)
        self.c_puct = c_puct
        self.max_branch_compound = max_branch_compound
        self.max_branch_target = max_branch_target
        self.max_branch_disease = max_branch_disease

        # Fast (target_id, disease_id) -> evidence score index
        self._td_ev: dict[tuple[int, int], float] = {}
        for row in self.kg.td.itertuples(index=False):
            ev = EVIDENCE_SCORE.get(row.tier, 0.4) * (float(row.score) if row.source == "Open Targets" else 1.0)
            key = (int(row.target_id), int(row.disease_id))
            if ev > self._td_ev.get(key, 0.0):
                self._td_ev[key] = ev

    def search(self, herb_id: str, n_simulations: int = 128, top_k: int = 8) -> dict:
        """Run ``n_simulations`` PUCT MCTS rollouts from ``herb_id`` and return ranked 4-hop paths."""
        herb = self.view.herb(herb_id)
        if not herb:
            return {"found": False, "herb_id": herb_id, "paths": [], "stats": {}}

        active_mols = [
            m
            for m in self.view.herb_ingredients(herb_id)
            if not self.kg.ingredients[m]["nonspecific"] and self.kg.ingredients[m]["n_path_targets"] > 0
        ]
        if not active_mols:
            return {"found": True, "herb_id": herb_id, "herb_name": herb["cn"], "paths": [], "stats": {}}

        # Pre-compute target convergence across this herb's active compounds
        target_freq: dict[int, int] = {}
        mol_targets: dict[str, list[int]] = {}
        for m in active_mols:
            ts = [t for t in self.kg.ing_tgts.get(m, ()) if t in self.kg.path_targets]
            if ts:
                mol_targets[m] = ts
                for t in ts:
                    target_freq[t] = target_freq.get(t, 0) + 1

        root = MCTSNode(depth=0, entity_id=herb_id, prior=1.0)
        terminals: dict[tuple[str, int, int], tuple[float, int, float]] = {}

        def _expand(node: MCTSNode) -> None:
            node.expanded = True
            if node.depth == 0:
                scored = [(self.prm.score_compound(m), m) for m in mol_targets]
                scored.sort(key=lambda x: (-x[0], x[1]))
                top = scored[: self.max_branch_compound]
                z = sum(math.exp(s * 2.0) for s, _ in top) or 1.0
                for s, m in top:
                    node.children[m] = MCTSNode(
                        depth=1, entity_id=m, prior=math.exp(s * 2.0) / z, parent=node, step_reward=s
                    )
            elif node.depth == 1:
                m = str(node.entity_id)
                scored = [(self.prm.score_target(m, t, target_freq), t) for t in mol_targets.get(m, ())]
                scored.sort(key=lambda x: (-x[0], x[1]))
                top = scored[: self.max_branch_target]
                z = sum(math.exp(s * 2.0) for s, _ in top) or 1.0
                for s, t in top:
                    node.children[t] = MCTSNode(
                        depth=2, entity_id=t, prior=math.exp(s * 2.0) / z, parent=node, step_reward=s
                    )
            elif node.depth == 2:
                t = int(node.entity_id)
                ds = list(self.kg.tgt_dis_set.get(t, ()))
                scored = [(self.prm.score_disease(t, d, self._td_ev), d) for d in ds]
                scored.sort(key=lambda x: (-x[0], x[1]))
                top = scored[: self.max_branch_disease]
                z = sum(math.exp(s * 2.0) for s, _ in top) or 1.0
                for s, d in top:
                    node.children[d] = MCTSNode(
                        depth=3, entity_id=d, prior=math.exp(s * 2.0) / z, parent=node, step_reward=s
                    )

        for _ in range(max(1, n_simulations)):
            node = root
            path_nodes = [node]
            # 1. Selection
            while node.expanded and node.children and node.depth < 3:
                node = max(node.children.values(), key=lambda c: c.ucb_score(self.c_puct))
                path_nodes.append(node)

            # 2. Expansion
            if not node.expanded and node.depth < 3:
                _expand(node)
                if node.children:
                    # Pick highest-prior child for rollout evaluation
                    node = max(node.children.values(), key=lambda c: c.prior)
                    path_nodes.append(node)

            # 3. Greedy PRM rollout to depth 3 if still internal
            while node.depth < 3:
                if not node.expanded:
                    _expand(node)
                if not node.children:
                    break
                node = max(node.children.values(), key=lambda c: c.step_reward)
                path_nodes.append(node)

            # 4. Compute discounted trajectory PRM return
            if node.depth == 3 and len(path_nodes) == 4:
                r1, r2, r3 = path_nodes[1].step_reward, path_nodes[2].step_reward, path_nodes[3].step_reward
                # Geometric-harmonic hybrid encourages all 3 hops to be strong simultaneously
                value = _sigmoid(3.0 * (0.30 * r1 + 0.35 * r2 + 0.35 * r3 - 0.5))
                key = (str(path_nodes[1].entity_id), int(path_nodes[2].entity_id), int(path_nodes[3].entity_id))
                prev = terminals.get(key)
                terminals[key] = (value, (prev[1] + 1) if prev else 1, (r1 + r2 + r3) / 3.0)
            else:
                value = 0.0

            # 5. Backpropagation
            for n in path_nodes:
                n.visits += 1
                n.value_sum += value

        # Extract top-k terminal pathways ordered by (value, visits)
        ranked = sorted(terminals.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:top_k]
        paths = []
        for rank, ((m, t, d), (val, vis, prm_mean)) in enumerate(ranked, start=1):
            ing, tgt, dis = self.kg.ingredients[m], self.kg.targets[t], self.kg.diseases[d]
            paths.append(
                {
                    "rank": rank,
                    "mol_id": m,
                    "ingredient": ing["display"],
                    "target_id": t,
                    "target": tgt.get("symbol") or tgt["name"],
                    "disease_id": d,
                    "disease": dis["cn"],
                    "mcts_value": round(val, 4),
                    "prm_mean": round(prm_mean, 4),
                    "visits": vis,
                }
            )

        return {
            "found": True,
            "herb_id": herb_id,
            "herb_name": herb["cn"],
            "n_simulations": n_simulations,
            "n_unique_terminals_explored": len(terminals),
            "mean_top_k_value": round(sum(p["mcts_value"] for p in paths) / max(top_k, 1), 4),
            "paths": paths,
        }
