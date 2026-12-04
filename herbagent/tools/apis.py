"""外部生物学 / 文献数据库的轻量客户端（全部经 :mod:`http_cache` 缓存）。

| 函数 | 数据源 | 用途 |
|---|---|---|
| ``uniprot_batch`` / ``uniprot_search_name`` | UniProt REST | 靶点基因名、别名、功能注释 |
| ``pubchem_properties`` | PubChem PUG-REST | 成分理化性质、SMILES、CACTVS 指纹 |
| ``europepmc_search`` / ``cooccurrence`` | Europe PMC | 标题/摘要共现计数与代表文献 |
| ``pubmed_search`` | NCBI E-utilities | PubMed 检索与文献摘要信息 |
| ``string_network`` | STRING v12 | 蛋白互作（PPI）网络 |
| ``alphafold_model`` | AlphaFold DB | 靶点预测结构及置信度（pLDDT） |
"""
from __future__ import annotations

import base64
import re

import numpy as np

from .http_cache import cached_get, cached_post

# =====================================================================
# UniProt
# =====================================================================
UNIPROT_FIELDS = "accession,gene_primary,gene_synonym,protein_name,cc_function,organism_id,reviewed"
UNIPROT_ACC = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def _parse_uniprot(entry: dict) -> dict:
    genes = entry.get("genes") or [{}]
    g0 = genes[0] if genes else {}
    desc = entry.get("proteinDescription", {})
    rec = desc.get("recommendedName") or (desc.get("submissionNames") or [{}])[0]
    short = [s.get("value") for s in rec.get("shortNames", [])]
    for alt in desc.get("alternativeNames", []):
        short += [s.get("value") for s in alt.get("shortNames", [])]
    func = ""
    for c in entry.get("comments", []):
        if c.get("commentType") == "FUNCTION" and c.get("texts"):
            func = c["texts"][0].get("value", "")
            break
    func = re.sub(r"\s*\(PubMed:[^)]*\)", "", func)
    return {
        "accession": entry.get("primaryAccession"),
        "gene": (g0.get("geneName") or {}).get("value"),
        "gene_synonyms": [s.get("value") for s in g0.get("synonyms", [])],
        "protein_full": ((rec.get("fullName") or {}).get("value")),
        "protein_short": [s for s in short if s],
        "function": func[:600],
        "taxon": (entry.get("organism") or {}).get("taxonId"),
        "reviewed": "reviewed" in (entry.get("entryType") or "").lower() and "unreviewed" not in (entry.get("entryType") or "").lower(),
    }


def uniprot_batch(accessions: list[str]) -> dict[str, dict]:
    """批量按 accession 查询（每批 ≤100 个）。返回 {accession: info}。"""
    out: dict[str, dict] = {}
    accs = [a for a in accessions if a and UNIPROT_ACC.match(a)]  # 原表中混有少量基因名（如 PDE5A）
    for i in range(0, len(accs), 100):
        chunk = accs[i:i + 100]
        q = " OR ".join(f"accession:{a}" for a in chunk)
        data = cached_get("https://rest.uniprot.org/uniprotkb/search",
                          {"query": q, "fields": UNIPROT_FIELDS, "format": "json", "size": 500})
        for e in (data or {}).get("results", []):
            info = _parse_uniprot(e)
            out[info["accession"]] = info
            for sec in e.get("secondaryAccessions", []) or []:
                out.setdefault(sec, info)
    return out


def uniprot_search_name(protein_name: str, taxon: int = 9606) -> dict | None:
    """按蛋白名检索人源 Swiss-Prot 条目（用于原表缺失 UniProt ID 的靶点）。"""
    name = protein_name.replace('"', "")
    q = f'(protein_name:"{name}") AND (organism_id:{taxon}) AND (reviewed:true)'
    data = cached_get("https://rest.uniprot.org/uniprotkb/search",
                      {"query": q, "fields": UNIPROT_FIELDS, "format": "json", "size": 1})
    res = (data or {}).get("results", [])
    return _parse_uniprot(res[0]) if res else None


# =====================================================================
# PubChem
# =====================================================================
PUBCHEM_PROPS = ("MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,"
                 "ConnectivitySMILES,Fingerprint2D")


def pubchem_properties(name: str) -> dict | None:
    """按化合物名称查询 PubChem（POST 方式，兼容名称中的特殊字符）。"""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/property/{PUBCHEM_PROPS}/JSON"
    data = cached_post(url, {"name": name})
    props = ((data or {}).get("PropertyTable") or {}).get("Properties") or []
    if not props:
        return None
    p = props[0]
    return {
        "cid": p.get("CID"),
        "mw": float(p["MolecularWeight"]) if p.get("MolecularWeight") else None,
        "xlogp": p.get("XLogP"),
        "tpsa": p.get("TPSA"),
        "hbd": p.get("HBondDonorCount"),
        "hba": p.get("HBondAcceptorCount"),
        "rotb": p.get("RotatableBondCount"),
        "smiles": p.get("ConnectivitySMILES"),
        "fp": p.get("Fingerprint2D"),
    }


def decode_cactvs(fp_b64: str) -> np.ndarray:
    """解码 PubChem 881 位 CACTVS 子结构指纹（前 4 字节为长度头）。"""
    raw = base64.b64decode(fp_b64)[4:]
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    return bits[:881].astype(bool)


def druglikeness(p: dict) -> dict:
    """Lipinski 五规则 + Veber 规则，返回违例数与是否类药（近似 TCMSP 的 OB/DL 口服活性筛选）。"""
    viol = 0
    if p.get("mw") and p["mw"] > 500:
        viol += 1
    if p.get("xlogp") is not None and p["xlogp"] > 5:
        viol += 1
    if p.get("hbd") is not None and p["hbd"] > 5:
        viol += 1
    if p.get("hba") is not None and p["hba"] > 10:
        viol += 1
    veber = (p.get("tpsa") is None or p["tpsa"] <= 140) and (p.get("rotb") is None or p["rotb"] <= 10)
    return {"lipinski_violations": viol, "veber": bool(veber), "druglike": bool(viol <= 1 and veber)}


# =====================================================================
# 文献：Europe PMC / PubMed
# =====================================================================
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _terms_clause(terms: list[str]) -> str:
    uniq = []
    for t in terms:
        t = (t or "").replace('"', "").strip()
        if len(t) >= 2 and t.lower() not in [u.lower() for u in uniq]:
            uniq.append(t)
    return "(" + " OR ".join(f'TITLE_ABS:"{t}"' for t in uniq[:4]) + ")"


def europepmc_search(query: str, page_size: int = 3) -> dict:
    data = cached_get(EPMC, {"query": query, "format": "json", "pageSize": page_size, "resultType": "lite"})
    if not data:
        return {"hits": 0, "papers": []}
    papers = []
    for r in (data.get("resultList") or {}).get("result", []):
        papers.append({"pmid": r.get("pmid"), "title": r.get("title"), "journal": r.get("journalTitle"),
                       "year": r.get("pubYear"), "doi": r.get("doi")})
    return {"hits": int(data.get("hitCount") or 0), "papers": papers}


def cooccurrence(terms_a: list[str], terms_b: list[str], page_size: int = 2) -> dict:
    """统计两组同义词在标题/摘要中的共现文献数，并返回代表文献。"""
    q = f"{_terms_clause(terms_a)} AND {_terms_clause(terms_b)}"
    res = europepmc_search(q, page_size=page_size)
    res["query"] = q
    return res


def pubmed_search(term: str, retmax: int = 5) -> dict:
    """PubMed esearch + esummary。"""
    s = cached_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                   {"db": "pubmed", "term": term, "retmode": "json", "retmax": retmax, "sort": "relevance"})
    if not s:
        return {"count": 0, "papers": []}
    ids = s["esearchresult"].get("idlist", [])
    papers = []
    if ids:
        summ = cached_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                          {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}) or {}
        res = summ.get("result", {})
        for pid in ids:
            d = res.get(pid, {})
            papers.append({"pmid": pid, "title": d.get("title"), "journal": d.get("fulljournalname"),
                           "year": (d.get("pubdate") or "")[:4]})
    return {"count": int(s["esearchresult"].get("count", 0)), "papers": papers}


# =====================================================================
# STRING / AlphaFold
# =====================================================================
def string_network(genes: list[str], required_score: int = 400) -> list[dict]:
    """STRING 人类 PPI 网络（combined score ≥ required_score/1000）。"""
    genes = sorted({g for g in genes if g})[:200]
    if len(genes) < 2:
        return []
    data = cached_post("https://string-db.org/api/json/network",
                       {"identifiers": "\r".join(genes), "species": 9606, "required_score": required_score,
                        "caller_identity": "tcm_multiagent"})
    edges = []
    for e in data or []:
        edges.append({"a": e.get("preferredName_A"), "b": e.get("preferredName_B"), "score": e.get("score")})
    return edges


def alphafold_model(uniprot: str) -> dict | None:
    data = cached_get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}")
    if not data:
        return None
    m = data[0]
    return {"model_id": m.get("modelEntityId") or m.get("entryId"), "mean_plddt": m.get("globalMetricValue"),
            "pdb_url": m.get("pdbUrl"), "version": m.get("latestVersion")}
