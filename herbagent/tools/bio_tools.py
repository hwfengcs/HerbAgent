"""生物学分析工具（Bio 类）。

| 工具 | 方法 | 对应网络药理学分析步骤 |
|---|---|---|
| enrichment_analysis | 超几何检验 + Benjamini-Hochberg 校正（与 R clusterProfiler::enricher 同法）；可选 R 后端 | KEGG / GO 富集 |
| ppi_network | STRING v12 PPI + 度中心性 / 介数中心性 | 核心靶点筛选 |
| target_function | UniProt 功能注释 | 靶点功能解读 |
| ingredient_druglikeness | PubChem 理化性质 + Lipinski / Veber 规则 | 活性成分（ADME）筛选 |
| similar_ingredients | PubChem CACTVS 指纹 Tanimoto 相似度，相似成分靶点迁移（SEA 思想） | 未知成分的靶点预测 |
| protein_structure | AlphaFold DB 预测结构与 pLDDT | 分子对接可行性评估 |
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import hypergeom

from ..config import RESOURCES_DIR, ROOT
from .apis import alphafold_model, decode_cactvs, druglikeness, pubchem_properties, string_network
from .base import RunContext, register
from .kg_tools import STRONG_LINK

LIBRARIES = {"KEGG": "KEGG_2021_Human", "GO_BP": "GO_Biological_Process_2023"}
R_SCRIPT = ROOT / "scripts" / "r" / "enrich.R"


@lru_cache(maxsize=4)
def load_gmt(library: str) -> tuple[dict[str, frozenset], frozenset]:
    path = RESOURCES_DIR / "genesets" / f"{LIBRARIES[library]}.gmt"
    sets: dict[str, frozenset] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p for p in line.split("\t") if p]
        if len(parts) >= 3:
            sets[parts[0]] = frozenset(g.split(",")[0].upper() for g in parts[1:])
    universe = frozenset().union(*sets.values())
    return sets, universe


def bh_adjust(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def enrich_python(genes: set[str], library: str, min_overlap: int = 2) -> list[dict]:
    sets, universe = load_gmt(library)
    query = {g.upper() for g in genes} & universe
    n, N = len(query), len(universe)
    rows = []
    for term, members in sets.items():
        k = len(query & members)
        if k >= min_overlap:
            rows.append((term, k, len(members), hypergeom.sf(k - 1, N, len(members), n), sorted(query & members)))
    if not rows:
        return []
    padj = bh_adjust(np.array([r[3] for r in rows]))
    res = [{"term": r[0], "overlap": r[1], "set_size": r[2], "gene_ratio": f"{r[1]}/{n}", "pvalue": float(r[3]),
            "padj": float(q), "genes": r[4]} for r, q in zip(rows, padj)]
    return sorted(res, key=lambda x: x["pvalue"])


def enrich_r(genes: set[str], library: str, min_overlap: int = 2) -> list[dict] | None:
    """R 后端（base R 的 phyper + p.adjust，与 Python 实现等价）。本机无 Rscript 时返回 None。"""
    rscript = shutil.which("Rscript")
    if not rscript:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        gfile, ofile = Path(tmp) / "genes.txt", Path(tmp) / "out.tsv"
        gfile.write_text("\n".join(sorted(genes)), encoding="utf-8")
        gmt = RESOURCES_DIR / "genesets" / f"{LIBRARIES[library]}.gmt"
        subprocess.run([rscript, str(R_SCRIPT), str(gmt), str(gfile), str(ofile), str(min_overlap)],
                       check=True, capture_output=True, timeout=120)
        with ofile.open(encoding="utf-8") as f:
            return [{"term": r["term"], "overlap": int(r["overlap"]), "set_size": int(r["set_size"]),
                     "gene_ratio": r["gene_ratio"], "pvalue": float(r["pvalue"]), "padj": float(r["padj"]),
                     "genes": r["genes"].split("/")} for r in csv.DictReader(f, delimiter="\t")]


@register("enrichment_analysis", "bio", "通路富集分析",
          "对一组靶点基因做 KEGG 通路或 GO 生物过程富集分析（超几何检验+BH校正），返回显著富集的条目。",
          {"type": "object", "properties": {
              "genes": {"type": "array", "items": {"type": "string"}, "description": "基因符号列表"},
              "library": {"type": "string", "enum": ["KEGG", "GO_BP"], "default": "KEGG"},
              "top_k": {"type": "integer", "default": 10}},
           "required": ["genes"]})
def enrichment_analysis(ctx: RunContext, genes: list[str], library: str = "KEGG", top_k: int = 10) -> dict:
    genes = {g for g in genes if g}
    backend = ctx.opt("enrich_backend", "python")
    res = enrich_r(genes, library) if backend == "r" else None
    used = "R" if res is not None else "python"
    if res is None:
        res = enrich_python(genes, library)
    sig = [r for r in res if r["padj"] < 0.05]
    top = (sig or res)[:top_k]
    for r in top:
        r["genes"] = r["genes"][:12]
    return {"library": library, "backend": used, "n_genes": len(genes), "n_significant": len(sig), "terms": top,
            "summary": [f"{r['term']} ({r['gene_ratio']}, padj={r['padj']:.1e})" for r in top[:5]]}


@register("ppi_network", "bio", "PPI网络分析",
          "基于 STRING 数据库构建靶点蛋白互作网络（置信度≥0.4），计算度中心性与介数中心性，识别核心（hub）靶点。",
          {"type": "object", "properties": {"genes": {"type": "array", "items": {"type": "string"}},
                                            "top_k": {"type": "integer", "default": 10}}, "required": ["genes"]})
def ppi_network(ctx: RunContext, genes: list[str], top_k: int = 10) -> dict:
    edges = string_network(genes)
    g = nx.Graph()
    g.add_nodes_from({x for x in genes if x})
    for e in edges:
        g.add_edge(e["a"], e["b"], weight=e["score"])
    if g.number_of_edges() == 0:
        return {"n_nodes": g.number_of_nodes(), "n_edges": 0, "hubs": [], "edges": []}
    deg = dict(g.degree())
    btw = nx.betweenness_centrality(g)
    hubs = sorted(g.nodes, key=lambda n: (-deg[n], -btw[n]))[:top_k]
    return {"n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(),
            "hubs": [{"gene": n, "degree": deg[n], "betweenness": round(btw[n], 4)} for n in hubs],
            "edges": [{"a": a, "b": b, "score": round(d["weight"], 3)} for a, b, d in g.edges(data=True)][:120],
            "degree": deg,
            "summary": {"n_edges": g.number_of_edges(), "hubs": [f"{n}(deg={deg[n]})" for n in hubs[:6]]}}


@register("target_function", "bio", "靶点功能注释",
          "查询靶点蛋白的 UniProt 功能注释。",
          {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]})
def target_function(ctx: RunContext, target: str) -> dict:
    hit = ctx.linker.link(target, types=("target",), min_score=STRONG_LINK)
    if not hit:
        return {"target": target, "found": False}
    t = ctx.kg.targets[hit["id"]]
    return {"target": t.get("symbol") or t["name"], "found": True, "uniprot": t.get("accession") or t.get("uniprot"),
            "protein": t["name"], "cn": t["cn"], "function": t.get("function") or ""}


@register("ingredient_druglikeness", "bio", "类药性评估",
          "评估成分的口服类药性：PubChem 理化性质（分子量、XLogP、TPSA、氢键供受体、可旋转键）与 Lipinski/Veber 规则。",
          {"type": "object", "properties": {"ingredient": {"type": "string", "description": "成分名（中/英文）"}},
           "required": ["ingredient"]})
def ingredient_druglikeness(ctx: RunContext, ingredient: str) -> dict:
    hit = ctx.linker.link(ingredient, types=("ingredient",), min_score=STRONG_LINK)
    props = None
    if hit:
        r = ctx.kg.ingredients[hit["id"]]
        if r.get("cid") == r.get("cid"):  # 非 NaN
            props = {k: r.get(k) for k in ("cid", "mw", "xlogp", "tpsa", "hbd", "hba", "rotb")}
        name = r["en"]
    else:
        name = ingredient
    if props is None:
        p = pubchem_properties(name)
        props = {k: p.get(k) for k in ("cid", "mw", "xlogp", "tpsa", "hbd", "hba", "rotb")} if p else None
    if not props:
        return {"ingredient": ingredient, "found": False}
    props = {k: (None if v != v else v) for k, v in props.items()}  # NaN → None
    return {"ingredient": hit["name"] if hit else ingredient, "found": True, **props, **druglikeness(props)}


def _query_fp(ctx: RunContext, query: str) -> tuple[np.ndarray | None, str | None]:
    hit = ctx.linker.link(query, types=("ingredient",), min_score=STRONG_LINK)
    if hit:
        fp = ctx.kg.ingredients[hit["id"]].get("fp")
        if isinstance(fp, str) and fp:
            return decode_cactvs(fp), hit["id"]
    p = pubchem_properties(query)
    if p and p.get("fp"):
        return decode_cactvs(p["fp"]), None
    return None, None


@register("similar_ingredients", "bio", "结构相似性检索",
          "按化学结构（PubChem CACTVS 子结构指纹，Tanimoto 相似度）在图谱中检索相似成分，并迁移其靶点"
          "（相似性集成方法 SEA 的思想），用于预测图谱未收录成分的潜在靶点。",
          {"type": "object", "properties": {"ingredient": {"type": "string", "description": "成分英文名或图谱成分名"},
                                            "top_k": {"type": "integer", "default": 5},
                                            "min_sim": {"type": "number", "default": 0.75}},
           "required": ["ingredient"]})
def similar_ingredients(ctx: RunContext, ingredient: str, top_k: int = 5, min_sim: float = 0.75) -> dict:
    fpmat = ctx.kg.fingerprints
    if fpmat is None:
        return {"ingredient": ingredient, "found": False, "message": "指纹库未构建"}
    q, self_id = _query_fp(ctx, ingredient)
    if q is None:
        return {"ingredient": ingredient, "found": False, "message": "PubChem 未检索到该成分结构"}
    ids, mat = fpmat
    inter = mat.astype(np.int32) @ q.astype(np.int32)
    union = mat.sum(1) + q.sum() - inter
    sim = np.where(union > 0, inter / np.maximum(union, 1), 0)
    order = np.argsort(-sim)
    out = []
    for i in order:
        if len(out) >= top_k or sim[i] < min_sim:
            break
        m = ids[i]
        if m == self_id or not ctx.view.ingredient_visible(m):
            continue
        r = ctx.kg.ingredients[m]
        tg = sorted(ctx.view.ingredient_targets(m), key=lambda t: -ctx.kg.targets[t]["n_diseases"])
        out.append({"id": m, "name": r["display"], "en": r["en"], "similarity": round(float(sim[i]), 3),
                    "targets": [ctx.kg.targets[t]["symbol"] or ctx.kg.targets[t]["name"] for t in tg[:8]]})
    return {"ingredient": ingredient, "found": True, "similar": out,
            "summary": [f"{x['name']}({x['similarity']})" for x in out]}


@register("protein_structure", "bio", "蛋白结构查询",
          "查询靶点在 AlphaFold DB 中的预测结构及平均 pLDDT 置信度，用于评估分子对接验证的可行性。",
          {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]})
def protein_structure(ctx: RunContext, target: str) -> dict:
    hit = ctx.linker.link(target, types=("target",), min_score=STRONG_LINK)
    if not hit:
        return {"target": target, "found": False}
    t = ctx.kg.targets[hit["id"]]
    acc = t.get("accession") or t.get("uniprot")
    m = alphafold_model(acc) if isinstance(acc, str) else None
    return {"target": t.get("symbol") or t["name"], "uniprot": acc, "found": bool(m), **(m or {})}
