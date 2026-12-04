"""数据集构建与排序权重训练共用的工具：文献共现缓存、参考通路候选池。"""
from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from .config import DATASET_DIR, PROCESSED_DIR
from .kg.graph import TCMKG, KGView
from .tools.literature import disease_terms, entity_record_terms, ingredient_searchable, pair_support

LIT_DIR = PROCESSED_DIR / "literature"


def pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


class LitCache:
    """文献共现查询（优先读步骤 5 的结果表，缺失时实时查询并写入 HTTP 缓存）。"""

    def __init__(self, kg: TCMKG):
        self.kg = kg
        self.it, self.ty = {}, {}
        if (LIT_DIR / "it_cooc.parquet").exists():
            df = pd.read_parquet(LIT_DIR / "it_cooc.parquet")
            self.it = {(m, int(t)): (int(h), p) for m, t, h, p in zip(df.mol_id, df.target_id, df.hits, df.papers)}
        if (LIT_DIR / "ty_cooc.parquet").exists():
            df = pd.read_parquet(LIT_DIR / "ty_cooc.parquet")
            self.ty = {(int(t), int(d)): (int(h), p) for t, d, h, p in zip(df.target_id, df.disease_id, df.hits, df.papers)}

    def get_it(self, m: str, t: int) -> tuple[int, list]:
        if (m, t) not in self.it:
            if not ingredient_searchable(self.kg.ingredients[m]):
                self.it[(m, t)] = (0, "[]")
            else:
                r = pair_support(entity_record_terms(self.kg, "ingredient", m), entity_record_terms(self.kg, "target", t))
                self.it[(m, t)] = (r["hits"], json.dumps(r["papers"], ensure_ascii=False))
        h, p = self.it[(m, t)]
        return h, json.loads(p) if isinstance(p, str) else p

    def get_ty(self, t: int, d: int) -> tuple[int, list]:
        if (t, d) not in self.ty:
            r = pair_support(entity_record_terms(self.kg, "target", t), disease_terms(self.kg.diseases[d]))
            self.ty[(t, d)] = (r["hits"], json.dumps(r["papers"], ensure_ascii=False))
        h, p = self.ty[(t, d)]
        return h, json.loads(p) if isinstance(p, str) else p


def with_core(p: pd.DataFrame) -> pd.DataFrame:
    """网络核心性：靶点汇聚度与疾病汇聚度在该药候选通路中的平均分位数。"""
    p = p.copy()
    p["core"] = (pct_rank(p.n_t_conv) + pct_rank(p.n_d_conv)) / 2
    return p


def drug_pool(view: KGView, lit: LitCache, herb_weights: dict) -> pd.DataFrame:
    """某药物的“文献佐证核心通路”池：核心性 ≥ 0.5 且两跳均有文献共现。"""
    p = view.candidate_paths(herb_weights)
    if p.empty:
        return p
    p = with_core(p)
    p = p[(p.core >= 0.5) & (p.f_druglike > 0)].copy()   # 排除已知非类药成分（如链状脂肪酸）
    p["lit_it"] = [lit.get_it(m, int(t))[0] for m, t in zip(p.mol_id, p.target_id)]
    p = p[p.lit_it >= 1].copy()
    if p.empty:
        return p
    p["lit_ty"] = [lit.get_ty(int(t), int(d))[0] for t, d in zip(p.target_id, p.disease_id)]
    return p[p.lit_ty >= 1].reset_index(drop=True)


def load_test_groups(path: Path = DATASET_DIR / "test.jsonl") -> "OrderedDict[str, list]":
    groups: OrderedDict[str, list] = OrderedDict()
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        groups.setdefault(r["drug_id"], []).append(r)
    return groups


def subset_groups(groups: "OrderedDict[str, list]", n: int, seed: int = 7) -> "OrderedDict[str, list]":
    """分层子集：按 setting 比例抽取 n 个药物（消融实验使用，固定随机种子保证各变体一致）。"""
    rng = random.Random(seed)
    by_set: dict[str, list] = {}
    for d, recs in groups.items():
        by_set.setdefault(recs[0]["setting"], []).append(d)
    total = len(groups)
    n = max(0, min(n, total))
    if not n:
        return OrderedDict()
    # 最大余数法：各层配额之和严格等于 n，避免独立 round 导致 60 变成 61。
    quotas = {s: n * len(ds) / total for s, ds in by_set.items()}
    minimum = 1 if n >= len(by_set) else 0
    counts = {s: max(minimum, int(q)) for s, q in quotas.items()}
    while sum(counts.values()) > n:
        s = max((s for s in counts if counts[s] > minimum), key=lambda s: counts[s] - quotas[s])
        counts[s] -= 1
    while sum(counts.values()) < n:
        s = max((s for s in counts if counts[s] < len(by_set[s])), key=lambda s: quotas[s] - counts[s])
        counts[s] += 1
    keep = []
    for s, ds in by_set.items():
        keep += rng.sample(ds, counts[s])
    selected = set(keep)
    return OrderedDict((d, groups[d]) for d in groups if d in selected)
