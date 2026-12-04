"""步骤 1：TCMSP 原始 Excel → 规范化图谱表（data/processed/kg/*.parquet）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.kg.build import build_base_tables  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(build_base_tables(), ensure_ascii=False, indent=2))
