"""Reverse disease-centric drug repurposing & target deconvolution engine.

Given a target disease (by Chinese/English name or ID) or custom gene target list,
reverse-traverses the in-memory knowledge graph:

    Disease  <-  Human Targets (M)  <-  Drug-like Active Compounds  <-  Herbs / Formulas

Ranks candidate botanical drugs by a statistically grounded composite score combining:
1. Hypergeometric enrichment p-value (BH FDR-corrected) of the drug's active targets
   against the disease's target module;
2. Multi-component convergence (distinct drug-like compounds hitting disease targets);
3. Compound specificity (IDF-weighted) & target-disease evidence quality.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.stats import hypergeom

from ..kg.graph import TCMKG, KGView, get_kg
from ..kg.linker import EntityLinker


@dataclass
class RepurposingCandidate:
    """One ranked therapeutic candidate for a target disease."""

    herb_id: str
    herb_name: str
    herb_en: str
    category: str
    overlap_targets: int
    drug_targets: int
    disease_targets: int
    n_compounds: int
    pvalue: float
    padj: float
    repurposing_score: float
    bridges: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "herb_id": self.herb_id,
            "herb_name": self.herb_name,
            "herb_en": self.herb_en,
            "category": self.category,
            "overlap_targets": self.overlap_targets,
            "drug_targets": self.drug_targets,
            "disease_targets": self.disease_targets,
            "n_compounds": self.n_compounds,
            "pvalue": float(f"{self.pvalue:.3e}"),
            "padj": float(f"{self.padj:.3e}"),
            "repurposing_score": round(self.repurposing_score, 4),
            "bridges": self.bridges,
        }


def _bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [1.0] * n
    prev = 1.0
    for rank_rev, (orig_i, p) in enumerate(reversed(indexed)):
        rank = n - rank_rev
        val = min(prev, p * n / rank)
        adj[orig_i] = min(1.0, max(0.0, val))
        prev = adj[orig_i]
    return adj


def repurpose_for_disease(
    disease_query: str,
    top_k: int = 10,
    kg: TCMKG | None = None,
) -> dict:
    """Screen all herbs in the KG to discover top multi-target repurposing candidates for ``disease_query``."""
    kg = kg or get_kg()
    linker = EntityLinker(KGView(kg))
    hit = linker.link(disease_query, types=("disease",), min_score=0.55)
    if not hit:
        return {
            "found": False,
            "query": disease_query,
            "message": f"Disease '{disease_query}' not found in the knowledge graph.",
            "candidates": [],
        }

    did = int(hit["id"])
    dis = kg.diseases[did]
    dis_targets = set(kg.dis_tgts.get(did, set())) & kg.human_targets
    if not dis_targets:
        return {
            "found": True,
            "disease": {"id": did, "name": dis["cn"], "en": dis["en"], "system": dis["system"]},
            "n_disease_targets": 0,
            "candidates": [],
        }

    # Background universe: all human targets linked to at least one disease
    universe = kg.path_targets
    n_bg = len(universe)
    dis_bg = dis_targets & universe
    k_dis = len(dis_bg)

    # Pre-map target -> best evidence score for this disease
    td_ev = {}
    for row in kg.td[kg.td.disease_id == did].itertuples(index=False):
        td_ev[int(row.target_id)] = max(td_ev.get(int(row.target_id), 0.0), float(row.score or 0.5))

    raw_rows = []
    for hid, herb in kg.herbs.items():
        mols = [m for m in kg.herb_ings.get(hid, ()) if not kg.ingredients[m]["nonspecific"]]
        if not mols:
            continue
        herb_targets: set[int] = set()
        hit_bridges: list[tuple[float, str, int]] = []
        hit_mols: set[str] = set()
        hit_targets: set[int] = set()

        for m in mols:
            ing = kg.ingredients[m]
            t_set = kg.ing_tgts.get(m, set()) & universe
            if not t_set:
                continue
            herb_targets |= t_set
            ov = t_set & dis_bg
            if ov:
                hit_mols.add(m)
                hit_targets |= ov
                dl = float(ing.get("druglike_score", 0.5))
                idf = float(ing.get("idf", 1.0))
                for t in ov:
                    bridge_w = (0.5 + 0.5 * dl) * (0.4 + 0.6 * min(idf / 4.0, 1.0)) * (0.5 + 0.5 * td_ev.get(t, 0.5))
                    hit_bridges.append((bridge_w, m, t))

        if not hit_targets:
            continue

        x = len(hit_targets)
        n_drug = len(herb_targets)
        pval = float(hypergeom.sf(x - 1, n_bg, k_dis, n_drug))
        raw_rows.append((hid, herb, x, n_drug, len(hit_mols), pval, hit_bridges))

    pvals = [r[5] for r in raw_rows]
    padjs = _bh_adjust(pvals)

    candidates: list[RepurposingCandidate] = []
    for (hid, herb, x, n_drug, n_mols, pval, hit_bridges), padj in zip(raw_rows, padjs):
        enr_term = min(-math.log10(max(padj, 1e-30)) / 10.0, 1.0)
        cov_term = x / max(k_dis, 1)
        conv_term = min(math.log1p(n_mols) / math.log1p(25), 1.0)
        score = 0.50 * enr_term + 0.30 * cov_term + 0.20 * conv_term

        hit_bridges.sort(key=lambda z: -z[0])
        seen_t: set[int] = set()
        top_bridges = []
        for bw, m, t in hit_bridges:
            if t in seen_t and len(top_bridges) >= 2:
                continue
            seen_t.add(t)
            ing, tgt = kg.ingredients[m], kg.targets[t]
            top_bridges.append(
                {
                    "mol_id": m,
                    "ingredient": ing["display"],
                    "ingredient_en": ing["en"],
                    "target_id": t,
                    "target": tgt.get("symbol") or tgt["name"],
                    "target_cn": tgt.get("cn", ""),
                    "bridge_weight": round(bw, 3),
                }
            )
            if len(top_bridges) >= 5:
                break

        candidates.append(
            RepurposingCandidate(
                herb_id=hid,
                herb_name=herb["cn"],
                herb_en=herb.get("en") or "",
                category=herb.get("category", ""),
                overlap_targets=x,
                drug_targets=n_drug,
                disease_targets=k_dis,
                n_compounds=n_mols,
                pvalue=pval,
                padj=padj,
                repurposing_score=score,
                bridges=top_bridges,
            )
        )

    candidates.sort(key=lambda c: (-c.repurposing_score, c.padj, -c.overlap_targets))
    return {
        "found": True,
        "query": disease_query,
        "disease": {
            "id": did,
            "name": dis["cn"],
            "en": dis["en"],
            "system": dis["system"],
        },
        "n_disease_targets": k_dis,
        "n_screened_herbs": len(kg.herbs),
        "n_matched_herbs": len(candidates),
        "candidates": [c.to_dict() for c in candidates[: max(1, min(top_k, 50))]],
    }
