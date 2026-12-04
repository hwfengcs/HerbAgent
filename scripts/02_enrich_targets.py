"""步骤 2：靶点信息补全（UniProt）。

- 原表有 UniProt ID 的靶点：批量查询基因名、别名、蛋白简称、功能注释；
- 人源但缺 UniProt ID 的靶点：按蛋白名检索人源 Swiss-Prot 条目补齐；
输出 data/processed/enrich/targets_uniprot.parquet
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import PROCESSED_DIR  # noqa: E402
from herbagent.tools.apis import uniprot_batch, uniprot_search_name  # noqa: E402

KG = PROCESSED_DIR / "kg"
OUT = PROCESSED_DIR / "enrich"
OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    targets = pd.read_parquet(KG / "targets.parquet")
    it = pd.read_parquet(KG / "ingredient_target.parquet")
    used = targets[targets.target_id.isin(it.target_id)]
    print("targets with ingredient edges:", len(used), "human:", int(used.is_human.sum()))

    info = uniprot_batch(used.uniprot.dropna().unique().tolist())
    rows = []
    for t in used.itertuples():
        rec, how = None, None
        if isinstance(t.uniprot, str) and t.uniprot in info:
            rec, how = info[t.uniprot], "table"
        elif t.is_human:
            rec, how = uniprot_search_name(t.name), "name_search"
        if rec:
            rows.append({"target_id": t.target_id, "accession": rec["accession"], "gene": rec["gene"],
                         "gene_synonyms": json.dumps(rec["gene_synonyms"]), "protein_short": json.dumps(rec["protein_short"]),
                         "function": rec["function"], "reviewed": rec["reviewed"], "taxon": rec["taxon"], "resolved_by": how})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "targets_uniprot.parquet", index=False)
    hu = used[used.is_human]
    print("resolved:", len(df), "| human resolved:", int(df.target_id.isin(hu.target_id).sum()), "/", len(hu))
    print(df.resolved_by.value_counts().to_dict())
    print(df.head(8)[["target_id", "accession", "gene", "resolved_by"]].to_string())
