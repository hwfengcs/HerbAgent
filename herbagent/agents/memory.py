"""记忆模块。

- **长期记忆（经验）**：由训练集学习得到的排序权重（data/resources/ranker_weights_*.json，见 scripts/07_train_ranker.py）
  与训练集中的范例病例（data/dataset/train.jsonl）。规划智能体按药物功效类别检索相似范例，
  元评审智能体以其为写作范式（few-shot），保证解释风格一致。
- **运行记忆**：系统每次运行的最终结果追加到 data/memory/runs.jsonl，前端“历史记录”与演示回放使用。
"""
from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path

from ..config import DATASET_DIR, ROOT

MEMORY_DIR = ROOT / "data" / "memory"
_lock = threading.Lock()


class CaseMemory:
    def __init__(self, train_path: Path = DATASET_DIR / "train.jsonl"):
        self.by_category: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        if train_path.exists():
            for line in train_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.by_category[r.get("drug_category", "其他")][r["drug"]].append(r)

    def retrieve(self, category: str | None, exclude: str | None = None, k: int = 2) -> list[dict]:
        """返回同功效类别的 k 个范例药物，每个附 2 条参考通路（精简）。"""
        pool = self.by_category.get(category or "", {})
        out = []
        for drug, recs in sorted(pool.items(), key=lambda kv: -len(kv[1])):
            if drug == exclude:
                continue
            out.append({"drug": drug, "paths": [
                {"path": r["answer_path"], "explanation": r["reference_explanation"][:160]} for r in recs[:2]]})
            if len(out) >= k:
                break
        return out


def save_run(result: dict) -> None:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with _lock, (MEMORY_DIR / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
