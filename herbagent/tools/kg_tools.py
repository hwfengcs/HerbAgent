"""知识图谱工具（TCMSP 图谱，KG 类）。

| 工具 | 功能 |
|---|---|
| search_entity | 实体检索与链接（药材/方剂/成分/靶点/疾病） |
| get_formula_composition | 方剂组成及君臣佐使 |
| get_herb_profile | 药材概况：功效分类、功效、成分/靶点规模 |
| get_herb_ingredients | 药材的活性成分（按可成路靶点数排序） |
| get_ingredient_targets | 成分作用的人源靶点 |
| get_target_diseases | 靶点关联疾病（含证据来源与等级） |
| get_ingredient_herbs | 含有某成分的药材（反向查询） |
| find_mechanism_paths | 枚举并排序“药物-成分-靶点-疾病”四跳通路（核心工具） |
| verify_path | 逐跳核验一条通路在图谱中是否成立 |
"""
from __future__ import annotations

import pandas as pd

from ..config import EVIDENCE_SCORE
from ..kg.graph import score_paths
from .base import RunContext, register

STRONG_LINK = 0.85  # 视为“同一实体”的最低链接得分（精确 / 别名 / 去炮制词）


# ---------------------------------------------------------------------------
def resolve_drug(ctx: RunContext, drug: str) -> dict | None:
    """把药物名解析为图谱中的方剂 / 药材 / 成分（仅接受强匹配）。"""
    hit = ctx.linker.link(drug, types=("formula", "herb", "ingredient"), min_score=STRONG_LINK)
    return hit


def drug_herb_weights(ctx: RunContext, drug: dict) -> tuple[dict, dict]:
    """返回 (herb_weights, extra_ingredients)。"""
    if drug["type"] == "formula":
        return {c["herb_id"]: c["weight"] for c in ctx.view.formula_components(drug["id"])}, {}
    if drug["type"] == "herb":
        return {drug["id"]: 1.0}, {}
    return {}, {drug["id"]: 1.0}


def path_record(ctx: RunContext, r, drug_name: str) -> dict:
    kg = ctx.kg
    ing, tgt, dis = kg.ingredients[r.mol_id], kg.targets[int(r.target_id)], kg.diseases[int(r.disease_id)]
    herb = kg.herbs.get(r.herb_id, {}).get("cn") if r.herb_id in kg.herbs else None
    return {
        "drug": drug_name,
        "via_herb": herb,
        "ingredient": {"id": r.mol_id, "name": ing["display"], "en": ing["en"]},
        "target": {"id": int(r.target_id), "symbol": tgt.get("symbol") or tgt["name"], "name": tgt["name"],
                   "cn": tgt["cn"]},
        "disease": {"id": int(r.disease_id), "name": dis["cn"], "en": dis["en"], "system": dis["system"]},
        "evidence": {"herb_ingredient": "E1", "ingredient_target": "E4", "target_disease": r.tier,
                     "td_source": r.source, "td_score": round(float(r.score), 3)},
        "features": {"tgt_conv": int(r.n_t_conv), "dis_conv": int(r.n_d_conv), "ing_deg": int(r.n_i_deg),
                     "druglike": float(r.f_druglike)},
        "kg_score": round(float(r.kg_score), 4),
    }


def select_diverse(df: pd.DataFrame, k: int, max_ing: int = 2, max_tgt: int = 2, max_dis: int = 2) -> pd.DataFrame:
    """贪心多样性筛选：限制同一成分 / 靶点 / 疾病在结果中的重复次数（输入需已按得分降序）。"""
    picked, ci, ct, cd = [], {}, {}, {}
    for limit_scale in (1, 2, 4):
        for idx, m, t, d in zip(df.index, df.mol_id, df.target_id, df.disease_id):
            if idx in picked:
                continue
            if ci.get(m, 0) < max_ing * limit_scale and ct.get(t, 0) < max_tgt * limit_scale \
                    and cd.get(d, 0) < max_dis * limit_scale:
                picked.append(idx)
                ci[m] = ci.get(m, 0) + 1
                ct[t] = ct.get(t, 0) + 1
                cd[d] = cd.get(d, 0) + 1
                if len(picked) >= k:
                    return df.loc[picked]
    return df.loc[picked]


def ranked_candidates(ctx: RunContext, herb_weights: dict, extra: dict | None = None,
                      disease_id: int | None = None, weights: dict | None = None) -> pd.DataFrame:
    p = ctx.view.candidate_paths(herb_weights, extra)
    if p.empty:
        return p
    if disease_id is not None:
        p = p[p.disease_id == int(disease_id)]
    p = p.copy()
    p["kg_score"] = score_paths(p, weights)
    return p.sort_values(["kg_score", "mol_id", "target_id", "disease_id"], ascending=[False, True, True, True])


# ---------------------------------------------------------------------------
@register("search_entity", "kg", "实体检索",
          "在中药知识图谱中检索实体（方剂/药材/成分/靶点/疾病），支持中文名、拼音、拉丁名、英文名、基因符号及别名。",
          {"type": "object", "properties": {
              "query": {"type": "string", "description": "实体名称"},
              "entity_type": {"type": "string", "enum": ["formula", "herb", "ingredient", "target", "disease"],
                              "description": "可选，限定实体类型"}},
           "required": ["query"]})
def search_entity(ctx: RunContext, query: str, entity_type: str | None = None) -> dict:
    res = ctx.linker.search(query, types=(entity_type,) if entity_type else None, k=5)
    return {"query": query, "results": res}


@register("get_formula_composition", "kg", "方剂组成",
          "查询方剂（中成药）的药材组成及君臣佐使角色。",
          {"type": "object", "properties": {"formula": {"type": "string", "description": "方剂名称"}},
           "required": ["formula"]})
def get_formula_composition(ctx: RunContext, formula: str) -> dict:
    hit = ctx.linker.link(formula, types=("formula",), min_score=STRONG_LINK)
    if not hit:
        return {"formula": formula, "found": False, "message": "图谱中未收录该方剂"}
    f = ctx.kg.formulas[hit["id"]]
    comps = [{"herb": ctx.kg.herbs[c["herb_id"]]["cn"], "herb_id": c["herb_id"], "role": c["role"],
              "note": c.get("notes")} for c in ctx.view.formula_components(hit["id"])]
    return {"formula": f["cn"], "found": True, "efficacy": f["efficacy"], "indication": f["indication"],
            "components": comps}


@register("get_herb_profile", "kg", "药材概况",
          "查询药材的功效分类、传统功效、成分数量与可成路的活性成分数量。",
          {"type": "object", "properties": {"herb": {"type": "string"}}, "required": ["herb"]})
def get_herb_profile(ctx: RunContext, herb: str) -> dict:
    hit = ctx.linker.link(herb, types=("herb",), min_score=STRONG_LINK)
    if not hit:
        return {"herb": herb, "found": False}
    h = ctx.view.herb(hit["id"])
    ings = ctx.view.herb_ingredients(hit["id"])
    active = [m for m in ings if ctx.kg.ingredients[m]["n_path_targets"] > 0 and not ctx.kg.ingredients[m]["nonspecific"]]
    return {"herb": h["cn"], "found": True, "herb_id": hit["id"], "latin": h["en"], "category": h["category"],
            "efficacy": h["efficacy"], "n_ingredients": len(ings), "n_active_ingredients": len(active)}


@register("get_herb_ingredients", "kg", "药材成分",
          "查询药材所含的活性成分（已剔除溶剂/简单小分子等非特异成分），按可成路靶点数降序。",
          {"type": "object", "properties": {"herb": {"type": "string"},
                                            "limit": {"type": "integer", "default": 25}}, "required": ["herb"]})
def get_herb_ingredients(ctx: RunContext, herb: str, limit: int = 25) -> dict:
    hit = ctx.linker.link(herb, types=("herb",), min_score=STRONG_LINK)
    if not hit:
        return {"herb": herb, "found": False, "ingredients": []}
    kg = ctx.kg
    rows = []
    for m in ctx.view.herb_ingredients(hit["id"]):
        r = kg.ingredients[m]
        if r["nonspecific"] or r["n_path_targets"] == 0:
            continue
        rows.append({"id": m, "name": r["display"], "en": r["en"], "n_targets": r["n_path_targets"],
                     "druglike": r["druglike_score"]})
    rows.sort(key=lambda x: -x["n_targets"])
    return {"herb": kg.herbs[hit["id"]]["cn"], "found": True, "total": len(rows), "ingredients": rows[:limit]}


@register("get_ingredient_targets", "kg", "成分靶点",
          "查询成分作用的人源靶点（仅返回有疾病关联的靶点）。",
          {"type": "object", "properties": {"ingredient": {"type": "string"},
                                            "limit": {"type": "integer", "default": 25}},
           "required": ["ingredient"]})
def get_ingredient_targets(ctx: RunContext, ingredient: str, limit: int = 25) -> dict:
    hit = ctx.linker.link(ingredient, types=("ingredient",), min_score=STRONG_LINK)
    if not hit:
        return {"ingredient": ingredient, "found": False, "targets": []}
    kg = ctx.kg
    rows = [{"id": t, "symbol": kg.targets[t]["symbol"] or kg.targets[t]["name"], "name": kg.targets[t]["cn"],
             "n_diseases": kg.targets[t]["n_diseases"]} for t in ctx.view.ingredient_targets(hit["id"])]
    rows.sort(key=lambda x: -x["n_diseases"])
    return {"ingredient": kg.ingredients[hit["id"]]["display"], "found": True, "total": len(rows), "targets": rows[:limit]}


@register("get_target_diseases", "kg", "靶点疾病",
          "查询靶点关联的疾病及证据来源（TCMSP/Open Targets/UniProt）与证据等级。",
          {"type": "object", "properties": {"target": {"type": "string", "description": "基因符号或靶点名"},
                                            "limit": {"type": "integer", "default": 25}}, "required": ["target"]})
def get_target_diseases(ctx: RunContext, target: str, limit: int = 25) -> dict:
    hit = ctx.linker.link(target, types=("target",), min_score=STRONG_LINK)
    if not hit:
        return {"target": target, "found": False, "diseases": []}
    kg = ctx.kg
    rows = []
    for d in ctx.view.target_diseases(hit["id"], dtypes=("common",)):
        dis = kg.diseases[int(d["disease_id"])]
        rows.append({"id": int(d["disease_id"]), "name": dis["cn"], "en": dis["en"], "system": dis["system"],
                     "source": d["source"], "tier": d["tier"], "score": round(float(d["score"]), 3)})
    rows.sort(key=lambda x: (-EVIDENCE_SCORE.get(x["tier"], 0), -x["score"]))
    return {"target": hit["name"], "found": True, "total": len(rows), "diseases": rows[:limit]}


@register("get_ingredient_herbs", "kg", "成分来源药材",
          "反向查询含有某成分的药材。",
          {"type": "object", "properties": {"ingredient": {"type": "string"}}, "required": ["ingredient"]})
def get_ingredient_herbs(ctx: RunContext, ingredient: str) -> dict:
    hit = ctx.linker.link(ingredient, types=("ingredient",), min_score=STRONG_LINK)
    if not hit:
        return {"ingredient": ingredient, "found": False, "herbs": []}
    hs = sorted(ctx.view.ingredient_herbs(hit["id"]), key=lambda h: len(ctx.view.herb_ingredients(h)))
    return {"ingredient": hit["name"], "found": True, "herbs": [ctx.kg.herbs[h]["cn"] for h in hs][:30], "total": len(hs)}


@register("find_mechanism_paths", "kg", "四跳通路检索",
          "核心工具：枚举药物（方剂/药材/成分）在图谱中的全部“药物-活性成分-靶点-疾病”四跳通路，"
          "按网络拓扑（多成分汇聚的核心靶点、多靶点汇聚的疾病）与证据等级打分，并做多样性筛选后返回前 top_k 条。",
          {"type": "object", "properties": {
              "drug": {"type": "string", "description": "方剂/药材/成分名称"},
              "top_k": {"type": "integer", "default": 15},
              "disease": {"type": "string", "description": "可选，限定疾病"}},
           "required": ["drug"]})
def find_mechanism_paths(ctx: RunContext, drug: str, top_k: int = 15, disease: str | None = None) -> dict:
    d = resolve_drug(ctx, drug)
    if not d:
        return {"drug": drug, "found": False, "paths": [], "message": "图谱中未收录该药物，需要借助相似药材/成分推断"}
    hw, extra = drug_herb_weights(ctx, d)
    dis_id = None
    if disease:
        dh = ctx.linker.link(disease, types=("disease",), min_score=0.7)
        dis_id = dh["id"] if dh else None
    p = ranked_candidates(ctx, hw, extra, dis_id)
    if p.empty:
        return {"drug": d["name"], "found": True, "paths": [], "message": "未找到可成路的四跳通路"}
    top = select_diverse(p, top_k)
    paths = [path_record(ctx, r, d["name"]) for r in top.itertuples()]
    return {"drug": d["name"], "drug_type": d["type"], "found": True, "n_candidates": int(len(p)), "paths": paths,
            "summary": {"drug": d["name"], "n_candidates": int(len(p)),
                        "top": [f"{x['ingredient']['name']}→{x['target']['symbol']}→{x['disease']['name']}" for x in paths[:5]]}}


def candidate_ids(ctx: RunContext, name: str, etype: str, min_score: float = STRONG_LINK) -> list:
    """同名实体可能对应多个 ID（如多个“癌症”条目），返回全部强匹配 ID。"""
    return [e["id"] for e in ctx.linker.search(name, types=(etype,), k=8) if e["score"] >= min_score]


def check_path_ids(ctx: RunContext, drug: dict | None, ings: list, tgts: list, diss: list) -> dict:
    """在候选 ID 组合中寻找一条成立的通路，返回每跳是否成立及命中的 ID。"""
    def hop1(i):
        if drug is None:
            return False
        if drug["type"] == "ingredient":
            return drug["id"] == i
        return ctx.view.edge_exists(drug["type"], drug["id"], "ingredient", i)
    best = {"drug_ingredient": False, "ingredient_target": False, "target_disease": False, "valid": False, "ids": None}
    for i in ings:
        h1 = hop1(i)
        best["drug_ingredient"] |= h1
        for t in tgts:
            h2 = ctx.view.edge_exists("ingredient", i, "target", t)
            best["ingredient_target"] |= h2
            for y in diss:
                h3 = ctx.view.edge_exists("target", t, "disease", y)
                best["target_disease"] |= h3
                if h1 and h2 and h3:
                    best.update(valid=True, ids={"ingredient": i, "target": t, "disease": y})
                    return best
    return best


@register("verify_path", "kg", "通路核验",
          "逐跳核验“药物-成分-靶点-疾病”通路的每条边是否存在于图谱中，返回每跳证据。",
          {"type": "object", "properties": {"drug": {"type": "string"}, "ingredient": {"type": "string"},
                                            "target": {"type": "string"}, "disease": {"type": "string"}},
           "required": ["drug", "ingredient", "target", "disease"]})
def verify_path(ctx: RunContext, drug: str, ingredient: str, target: str, disease: str) -> dict:
    d = resolve_drug(ctx, drug)
    res = check_path_ids(ctx, d, candidate_ids(ctx, ingredient, "ingredient"), candidate_ids(ctx, target, "target"),
                         candidate_ids(ctx, disease, "disease", 0.8))
    res["drug_linked"] = d["name"] if d else None
    return res
