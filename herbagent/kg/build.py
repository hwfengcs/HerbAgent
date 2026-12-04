"""第一步：把 TCMSP 原始 Excel 规范化为图谱表（parquet）。

输入：``data/raw/tcmsp/{node,relationship}/*.xlsx``（标准节点与关系表）
输出：``data/processed/kg/*.parquet``

处理内容
--------
- 统一列名（herb_id / mol_id / target_id / disease_id …）与 ID 类型；
- 关系表去重，丢弃引用了不存在节点的边；
- 成分节点表缺失的 140 个 MOL_ID，用 path_data 中的成分名补齐（可补 114 个）；
- 药材功效：合并 herb_efficacy_combined 与 efficacy_data，得到 (herb_id, 功效, 来源, 证据等级)。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import PROCESSED_DIR, RAW_DIR

KG_DIR = PROCESSED_DIR / "kg"


def _read(sub: str, name: str) -> pd.DataFrame:
    return pd.read_excel(RAW_DIR / sub / name)


def build_base_tables(out_dir: Path = KG_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 节点 ----------------
    herbs = _read("node", "herbs_data.xlsx").rename(columns={
        "herb_ID": "herb_id", "herb_cn_name": "cn", "herb_pinyin": "pinyin", "herb_en_name": "en"})
    herbs["image"] = herbs["herb_images"].map(lambda s: (json.loads(s) or [None])[0] if isinstance(s, str) else None)
    herbs = herbs[["herb_id", "cn", "pinyin", "en", "image"]]

    formulas = _read("node", "formulas_data.xlsx").drop(columns=["pinyin", "name"]).rename(columns={
        "formula_ID": "formula_id", "formula_cn_name": "cn", "formula_pinyin": "pinyin", "formula_en_name": "en",
        "formula_type": "ftype"})
    formulas = formulas[["formula_id", "cn", "pinyin", "en", "category", "ftype", "efficacy", "indication",
                         "source", "manufacturer"]]

    ings = _read("node", "ingredients_data.xlsx").rename(columns={
        "MOL_ID": "mol_id", "molecule_name": "en", "中文名": "cn", "中文来源": "cn_source"})
    targets = _read("node", "targets_data.xlsx").rename(columns={
        "target_ID": "target_id", "target_name": "name", "中文名": "cn", "中文来源": "cn_source", "uniprot_id": "uniprot"})
    targets["target_id"] = targets["target_id"].astype(int)
    targets = targets[["target_id", "name", "cn", "cn_source", "organism", "is_human", "uniprot"]]
    diseases = _read("node", "diseases_data.xlsx").rename(columns={
        "disease_ID": "disease_id", "disease_name": "en", "中文名": "cn", "中文来源": "cn_source"})
    diseases["disease_id"] = diseases["disease_id"].astype(int)
    efficacy = _read("node", "efficacy_data.xlsx").rename(columns={
        "efficacy_ID": "efficacy_id", "efficacy_name": "cn", "efficacy_en_name": "en"})

    # ---------------- 关系 ----------------
    hi = _read("relationship", "herb_ingredient_rel.xlsx").rename(columns={
        "herb_ID": "herb_id", "MOL_ID": "mol_id", "evidence_tier": "tier"})[["herb_id", "mol_id", "source", "tier"]]
    it = _read("relationship", "ingredient_target_rel.xlsx").rename(columns={
        "MOL_ID": "mol_id", "target_ID": "target_id", "evidence_tier": "tier"})[["mol_id", "target_id", "source", "tier"]]
    td = _read("relationship", "target_disease_rel.xlsx").rename(columns={
        "target_ID": "target_id", "disease_ID": "disease_id", "evidence_tier": "tier"})
    td = td[["target_id", "disease_id", "source", "score", "tier"]]
    fh = _read("relationship", "formula_herb_rel.xlsx").rename(columns={
        "formula_ID": "formula_id", "herb_ID": "herb_id", "herb_cn_name": "herb_alias", "evidence_tier": "tier"})
    fh = fh[fh["in_library"] == "是"][["formula_id", "herb_id", "herb_alias", "role", "dosage", "notes", "source", "tier"]]
    he = _read("relationship", "herb_efficacy_combined.xlsx").rename(columns={
        "herb_ID": "herb_id", "efficacy_ID": "efficacy_id", "evidence_tier": "tier"})
    he = he.merge(efficacy, on="efficacy_id", how="left")[["herb_id", "efficacy_id", "cn", "en", "source", "tier"]]
    tt = _read("relationship", "target_target_interactions.xlsx").rename(columns={
        "target_ID_1": "target_a", "target_ID_2": "target_b"})[["target_a", "target_b", "source"]]

    for df, cols in ((it, ["target_id"]), (td, ["target_id", "disease_id"])):
        for c in cols:
            df[c] = df[c].astype(int)

    # ---------------- 补齐缺失成分节点 ----------------
    referenced = set(hi.mol_id) | set(it.mol_id)
    missing = sorted(referenced - set(ings.mol_id))
    pd_names = pd.read_csv(RAW_DIR / "path_data_ingredients.csv").drop_duplicates("MOL_ID").set_index("MOL_ID")["molecule_name"]
    add = pd.DataFrame({
        "mol_id": missing,
        "en": [pd_names.get(m, m) for m in missing],
        "cn": [pd_names.get(m, m) for m in missing],      # 后续由 LLM 名称校对补中文名
        "cn_source": ["缺失补齐" for _ in missing],
    })
    ings = pd.concat([ings, add], ignore_index=True)

    # ---------------- 去重与引用完整性 ----------------
    hi = hi.drop_duplicates(["herb_id", "mol_id"])
    it = it.drop_duplicates(["mol_id", "target_id"])
    td = td.sort_values("score", ascending=False).drop_duplicates(["target_id", "disease_id"])
    hi = hi[hi.herb_id.isin(herbs.herb_id) & hi.mol_id.isin(ings.mol_id)]
    it = it[it.mol_id.isin(ings.mol_id) & it.target_id.isin(targets.target_id)]
    td = td[td.target_id.isin(targets.target_id) & td.disease_id.isin(diseases.disease_id)]

    tables = {"herbs": herbs, "formulas": formulas, "ingredients": ings, "targets": targets, "diseases": diseases,
              "efficacy": efficacy, "herb_ingredient": hi, "ingredient_target": it, "target_disease": td,
              "formula_herb": fh, "herb_efficacy": he, "target_target": tt}
    for name, df in tables.items():
        df.reset_index(drop=True).to_parquet(out_dir / f"{name}.parquet", index=False)

    stats = {name: int(len(df)) for name, df in tables.items()}
    stats["missing_ingredients_filled"] = int(sum(1 for m in missing if m in pd_names.index))
    stats["missing_ingredients_total"] = len(missing)
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
