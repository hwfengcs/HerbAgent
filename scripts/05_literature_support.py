"""步骤 5：文献共现证据（Europe PMC 标题/摘要）。

统计两类边的文献支持度，用于测试集“参考通路”的文献佐证筛选，同时作为系统文献工具的缓存：
- 靶点–疾病：所有关联常见病的靶点-疾病边（约 1.6k 对）
- 成分–靶点：可检索名称的活性成分 × 路径靶点（约 2.9 万对）

输出 data/processed/literature/{ty_cooc,it_cooc}.parquet
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import PROCESSED_DIR  # noqa: E402
from herbagent.kg.graph import TCMKG  # noqa: E402
from herbagent.tools.literature import (disease_terms, ingredient_searchable, ingredient_terms,  # noqa: E402
                                        pair_support, target_terms)

OUT = PROCESSED_DIR / "literature"
OUT.mkdir(parents=True, exist_ok=True)


def run(pairs: list[tuple], fn, label: str) -> list[dict]:
    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(fn, pairs), 1):
            rows.append(r)
            if i % 500 == 0:
                print(f"[{label}] {i}/{len(pairs)}", flush=True)
    return rows


if __name__ == "__main__":
    phases = sys.argv[1:] or ["ty", "it"]   # 可只运行某一阶段：python 05_literature_support.py ty
    kg = TCMKG()
    tdc = kg.td_path[kg.td_path.dtype == "common"]

    def ty(pair):
        t, d = pair
        res = pair_support(target_terms(kg.targets[t]), disease_terms(kg.diseases[d]))
        return {"target_id": t, "disease_id": d, "hits": res["hits"], "papers": json.dumps(res["papers"], ensure_ascii=False)}

    if "ty" in phases:
        ty_pairs = list(zip(tdc.target_id.astype(int), tdc.disease_id.astype(int)))
        ty_df = pd.DataFrame(run(ty_pairs, ty, "target-disease"))
        ty_df.to_parquet(OUT / "ty_cooc.parquet", index=False)
        print("ty done:", len(ty_df), "supported:", int((ty_df.hits > 0).sum()), flush=True)
    if "it" not in phases:
        sys.exit(0)

    itp = kg.it_path[kg.it_path.target_id.isin(tdc.target_id)]
    itp = itp[itp.mol_id.map(lambda m: ingredient_searchable(kg.ingredients[m]))]

    def it(pair):
        m, t = pair
        res = pair_support(ingredient_terms(kg.ingredients[m]), target_terms(kg.targets[t]))
        return {"mol_id": m, "target_id": t, "hits": res["hits"], "papers": json.dumps(res["papers"], ensure_ascii=False)}

    it_pairs = list(zip(itp.mol_id, itp.target_id.astype(int)))
    it_df = pd.DataFrame(run(it_pairs, it, "ingredient-target"))
    it_df.to_parquet(OUT / "it_cooc.parquet", index=False)
    print("it done:", len(it_df), "supported:", int((it_df.hits > 0).sum()), flush=True)
