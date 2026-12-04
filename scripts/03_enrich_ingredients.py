"""步骤 3：成分理化性质补全（PubChem）。

对所有存在靶点关系的成分（约 6,900 个）按英文名查询 PubChem：
CID、分子量、XLogP、TPSA、氢键供体/受体数、可旋转键数、SMILES、CACTVS 子结构指纹。
据此计算 Lipinski/Veber 类药性（近似 TCMSP 中 OB/DL 口服活性筛选），
指纹用于“相似度智能体”的结构相似性检索与靶点迁移。

输出 data/processed/enrich/ingredients_pubchem.parquet（可断点续跑：结果缓存在 http_cache）
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import PROCESSED_DIR  # noqa: E402
from herbagent.tools.apis import druglikeness, pubchem_properties  # noqa: E402

KG = PROCESSED_DIR / "kg"
OUT = PROCESSED_DIR / "enrich"
OUT.mkdir(parents=True, exist_ok=True)


def fetch(row):
    p = pubchem_properties(row.en) if isinstance(row.en, str) and row.en.strip() else None
    if not p:
        return None
    return {"mol_id": row.mol_id, **p, **druglikeness(p)}


if __name__ == "__main__":
    ings = pd.read_parquet(KG / "ingredients.parquet")
    it = pd.read_parquet(KG / "ingredient_target.parquet")
    todo = ings[ings.mol_id.isin(it.mol_id)].reset_index(drop=True)
    print("ingredients to query:", len(todo), flush=True)
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        for r in ex.map(fetch, todo.itertuples()):
            done += 1
            if r:
                rows.append(r)
            if done % 250 == 0:
                print(f"{done}/{len(todo)} resolved={len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "ingredients_pubchem.parquet", index=False)
    print("resolved:", len(df), "/", len(todo), "| druglike:", int(df.druglike.sum()))
