"""Network-based drug combination synergy & separation analysis.

Implements the landmark Network Separation Score s_AB (Menche et al., Science 2015;
Cheng et al., Nature Communications 2019) over the human target-target interaction
network:

    s_AB = <d_AB> - (<d_AA> + <d_BB>) / 2

where <d_AA>, <d_BB> are mean intra-module shortest-path distances between targets
of drug A / drug B, and <d_AB> is the mean shortest-path distance between A and B:
- s_AB > 0 with high shared disease coverage => complementary multi-module synergy
  (distinct biological neighborhoods converging on the same therapeutic pathways);
- s_AB <= 0 => overlapping / competitive target neighborhoods.
"""
from __future__ import annotations

from functools import lru_cache

import networkx as nx

from ..kg.graph import TCMKG, KGView, get_kg
from ..kg.linker import EntityLinker


@lru_cache(maxsize=1)
def _build_ppi_graph() -> nx.Graph:
    kg = get_kg()
    g = nx.Graph()
    tt = kg.tt
    if tt is not None and not tt.empty:
        cols = list(tt.columns)
        c1, c2 = cols[0], cols[1]
        for a, b in zip(tt[c1], tt[c2]):
            try:
                u, v = int(a), int(b)
            except (TypeError, ValueError):
                continue
            if u != v:
                g.add_edge(u, v)
    return g


def _drug_target_profile(kg: TCMKG, linker: EntityLinker, query: str) -> dict | None:
    hit = linker.link(query, types=("formula", "herb", "ingredient"), min_score=0.65)
    if not hit:
        return None

    mols: set[str] = set()
    if hit["type"] == "formula":
        for comp in kg.formula_herbs.get(hit["id"], []):
            mols |= kg.herb_ings.get(comp["herb_id"], set())
    elif hit["type"] == "herb":
        mols = set(kg.herb_ings.get(hit["id"], set()))
    else:
        mols = {hit["id"]}

    active_mols = {m for m in mols if m in kg.ingredients and not kg.ingredients[m]["nonspecific"]}
    targets: set[int] = set()
    for m in active_mols:
        targets |= kg.ing_tgts.get(m, set()) & kg.human_targets

    diseases: set[int] = set()
    for t in targets:
        diseases |= kg.tgt_dis_set.get(t, set())

    return {
        "id": hit["id"],
        "type": hit["type"],
        "name": hit["name"],
        "n_compounds": len(active_mols),
        "targets": targets,
        "diseases": diseases,
    }


def _mean_nearest_distance(g: nx.Graph, src: list[int], dst: list[int], self_exclude: bool) -> float | None:
    if not src or not dst:
        return None
    dst_set = set(dst)
    dists: list[float] = []
    for u in src:
        if u not in g:
            continue
        lengths = nx.single_source_shortest_path_length(g, u, cutoff=6)
        best = None
        for v in dst_set:
            if self_exclude and v == u:
                continue
            if v in lengths:
                d = float(lengths[v])
                if best is None or d < best:
                    best = d
                    if best == 0.0:
                        break
        if best is not None:
            dists.append(best)
    return sum(dists) / len(dists) if dists else None


def analyze_pair_synergy(drug_a: str, drug_b: str, kg: TCMKG | None = None) -> dict:
    """Compute network separation s_AB, target/disease overlap, and synergy class for two drugs."""
    kg = kg or get_kg()
    linker = EntityLinker(KGView(kg))
    pa = _drug_target_profile(kg, linker, drug_a)
    pb = _drug_target_profile(kg, linker, drug_b)
    if not pa or not pb:
        missing = [q for q, p in ((drug_a, pa), (drug_b, pb)) if not p]
        return {"found": False, "missing": missing, "message": f"Entity not found: {', '.join(missing)}"}

    ta, tb = pa["targets"], pb["targets"]
    shared_t = ta & tb
    union_t = ta | tb
    target_jaccard = len(shared_t) / max(len(union_t), 1)

    da, db = pa["diseases"], pb["diseases"]
    shared_d = da & db
    union_d = da | db
    disease_jaccard = len(shared_d) / max(len(union_d), 1)

    # Compute network separation s_AB over top-degree targets in the PPI graph (bounded for <80ms latency)
    ppi = _build_ppi_graph()
    in_a = sorted((t for t in ta if t in ppi), key=lambda t: -ppi.degree(t))[:60]
    in_b = sorted((t for t in tb if t in ppi), key=lambda t: -ppi.degree(t))[:60]

    d_aa = _mean_nearest_distance(ppi, in_a, in_a, self_exclude=True)
    d_bb = _mean_nearest_distance(ppi, in_b, in_b, self_exclude=True)
    d_ab_1 = _mean_nearest_distance(ppi, in_a, in_b, self_exclude=False)
    d_ab_2 = _mean_nearest_distance(ppi, in_b, in_a, self_exclude=False)

    s_ab: float | None = None
    if None not in (d_aa, d_bb, d_ab_1, d_ab_2):
        d_ab = 0.5 * (d_ab_1 + d_ab_2)
        s_ab = d_ab - 0.5 * (d_aa + d_bb)

    # Classify combination pharmacology regime
    if s_ab is not None and s_ab > 0.05 and disease_jaccard >= 0.25:
        regime = "complementary_synergy"
        regime_label = "互补协同（不同靶点模块汇聚同一疾病通路）"
    elif target_jaccard >= 0.35 or (s_ab is not None and s_ab <= 0.0):
        regime = "overlapping_potentiation"
        regime_label = "靶点重叠增效 / 竞争结合（高度共享靶点邻域）"
    else:
        regime = "independent_modules"
        regime_label = "独立作用模块（低靶点重叠与低通路交集）"

    # Rank shared diseases by combined target convergence from both drugs
    shared_disease_details = []
    for did in shared_d:
        dt = kg.dis_tgts.get(did, set())
        ca, cb = len(ta & dt), len(tb & dt)
        dis = kg.diseases[did]
        shared_disease_details.append(
            {
                "disease_id": did,
                "disease": dis["cn"],
                "disease_en": dis["en"],
                "system": dis["system"],
                "targets_a": ca,
                "targets_b": cb,
                "complementary_targets": len((ta | tb) & dt),
            }
        )
    shared_disease_details.sort(key=lambda x: (-x["complementary_targets"], -(x["targets_a"] * x["targets_b"])))

    shared_target_symbols = sorted(
        {kg.targets[t].get("symbol") or kg.targets[t]["name"] for t in shared_t if t in kg.targets}
    )[:20]

    return {
        "found": True,
        "drug_a": {"id": pa["id"], "type": pa["type"], "name": pa["name"], "n_compounds": pa["n_compounds"], "n_targets": len(ta)},
        "drug_b": {"id": pb["id"], "type": pb["type"], "name": pb["name"], "n_compounds": pb["n_compounds"], "n_targets": len(tb)},
        "metrics": {
            "separation_s_ab": round(s_ab, 4) if s_ab is not None else None,
            "target_jaccard": round(target_jaccard, 4),
            "disease_jaccard": round(disease_jaccard, 4),
            "shared_targets": len(shared_t),
            "union_targets": len(union_t),
            "shared_diseases": len(shared_d),
        },
        "regime": regime,
        "regime_label": regime_label,
        "shared_target_symbols": shared_target_symbols,
        "top_synergistic_diseases": shared_disease_details[:10],
    }
