"""步骤 0：下载富集分析所需的通路 / GO 基因集（来源：Enrichr 基因集库）。

- KEGG_2021_Human：KEGG 人类通路（约 320 条）
- GO_Biological_Process_2023：GO 生物过程（约 5,400 条）
保存为 data/resources/genesets/*.gmt，供 ``bio_tools.enrichment_analysis`` 离线做超几何检验。
"""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import RESOURCES_DIR  # noqa: E402

LIBS = ["KEGG_2021_Human", "GO_Biological_Process_2023"]

if __name__ == "__main__":
    out = RESOURCES_DIR / "genesets"
    out.mkdir(parents=True, exist_ok=True)
    for lib in LIBS:
        r = requests.get("https://maayanlab.cloud/Enrichr/geneSetLibrary",
                         params={"mode": "text", "libraryName": lib}, timeout=120)
        r.raise_for_status()
        lines = [ln for ln in r.text.splitlines() if ln.strip()]
        (out / f"{lib}.gmt").write_text("\n".join(lines), encoding="utf-8")
        print(lib, len(lines), "gene sets")
