"""运行时知识图谱（内存版 TCMSP 图谱）。

- :class:`TCMKG`：加载 ``data/processed`` 下的规范化表、外部补全信息与 LLM 标注，构建邻接索引。
  对象只读，可在多线程间共享。
- :class:`KGView`：图谱的“视图”，可遮蔽指定药材（评测“未见药物”泛化能力时使用：
  被遮蔽的药材在检索、成分查询、反向查询中都不可见，相当于系统从未收录该药）。
  所有工具与智能体都通过 KGView 访问图谱。

节点类型：药材 herb / 方剂 formula / 成分 ingredient / 靶点 target / 疾病 disease / 功效 efficacy
核心关系：方剂-组成→药材-含有→成分-作用于→靶点-关联→疾病
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EVIDENCE_SCORE, PROCESSED_DIR, RESOURCES_DIR, ROLE_WEIGHT

KG_DIR = PROCESSED_DIR / "kg"
ENRICH_DIR = PROCESSED_DIR / "enrich"
ANNOT_DIR = PROCESSED_DIR / "annot"

# 形如 FMT / GLY / IPA 的 PDB 配体代码式名称：多为溶剂、简单有机酸等非特异性小分子
_CODE_NAME = re.compile(r"^[A-Z0-9]{2,4}$")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass(frozen=True)
class Entity:
    type: str
    id: str | int
    name: str


class TCMKG:
    """只读的内存知识图谱。"""

    def __init__(self, kg_dir: Path = KG_DIR):
        t = {p.stem: pd.read_parquet(p) for p in kg_dir.glob("*.parquet")}
        self.stats_raw = _load_json(kg_dir / "stats.json")
        self._load_nodes(t)
        self._load_edges(t)
        self._derive()

    # ------------------------------------------------------------------ 节点
    def _load_nodes(self, t: dict[str, pd.DataFrame]) -> None:
        herb_cat = _load_json(ANNOT_DIR / "herb_category.json")
        he = t["herb_efficacy"]
        eff_by_herb = {h: g.to_dict("records") for h, g in he.groupby("herb_id")}
        self.herbs: dict[str, dict] = {}
        for r in t["herbs"].to_dict("records"):
            r["category"] = herb_cat.get(r["herb_id"], "未分类")
            r["efficacy"] = [e["cn"] for e in eff_by_herb.get(r["herb_id"], []) if e.get("cn")]
            self.herbs[r["herb_id"]] = r

        self.formulas = {r["formula_id"]: r for r in t["formulas"].to_dict("records")}
        self.formula_herbs: dict[str, list[dict]] = defaultdict(list)
        for r in t["formula_herb"].to_dict("records"):
            r["weight"] = ROLE_WEIGHT.get(r.get("role"), 0.8)
            self.formula_herbs[r["formula_id"]].append(r)

        ing_fix = _load_json(ANNOT_DIR / "ingredient_cn_fix.json")
        ings = t["ingredients"].copy()
        ings["cn_raw"] = ings["cn"]
        ings["cn"] = [ing_fix.get(m, c) for m, c in zip(ings.mol_id, ings.cn)]
        pc_path = ENRICH_DIR / "ingredients_pubchem.parquet"
        if pc_path.exists():
            pc = pd.read_parquet(pc_path)
            ings = ings.merge(pc, on="mol_id", how="left")
        self.ingredients = {r["mol_id"]: r for r in ings.to_dict("records")}

        tgt_fix = _load_json(ANNOT_DIR / "target_cn_fix.json")
        tg = t["targets"].copy()
        tg["cn"] = [tgt_fix.get(str(i), c) for i, c in zip(tg.target_id, tg.cn)]
        up_path = ENRICH_DIR / "targets_uniprot.parquet"
        if up_path.exists():
            up = pd.read_parquet(up_path)
            tg = tg.merge(up, on="target_id", how="left")
        self.targets = {int(r["target_id"]): r for r in tg.to_dict("records")}

        dis_ann = _load_json(ANNOT_DIR / "disease_annot.json")
        self.diseases = {}
        for r in t["diseases"].to_dict("records"):
            a = dis_ann.get(str(r["disease_id"]), {})
            r["cn_raw"] = r["cn"]
            r["cn"] = re.sub(r"[，,（(]\s*(未特指|未明确|非特异性|未特定)\s*[）)]?$", "", a.get("cn") or r["cn"])
            r["system"] = a.get("system", "其他")
            r["dtype"] = a.get("type", "unknown")
            self.diseases[int(r["disease_id"])] = r
        self.efficacy = t["efficacy"]

    # ------------------------------------------------------------------ 关系
    def _load_edges(self, t: dict[str, pd.DataFrame]) -> None:
        self.hi = t["herb_ingredient"][["herb_id", "mol_id", "source", "tier"]].copy()
        self.it = t["ingredient_target"][["mol_id", "target_id", "source", "tier"]].copy()
        td = t["target_disease"].copy()
        td["dtype"] = td.disease_id.map(lambda d: self.diseases[d]["dtype"])
        td["system"] = td.disease_id.map(lambda d: self.diseases[d]["system"])
        self.td = td
        self.tt = t["target_target"]

        self.herb_ings: dict[str, set] = defaultdict(set)
        self.ing_herbs: dict[str, set] = defaultdict(set)
        for h, m in zip(self.hi.herb_id, self.hi.mol_id):
            self.herb_ings[h].add(m)
            self.ing_herbs[m].add(h)
        self.ing_tgts: dict[str, set] = defaultdict(set)
        self.tgt_ings: dict[int, set] = defaultdict(set)
        for m, tid in zip(self.it.mol_id, self.it.target_id):
            self.ing_tgts[m].add(int(tid))
            self.tgt_ings[int(tid)].add(m)
        self.tgt_dis: dict[int, list[dict]] = defaultdict(list)
        self.tgt_dis_set: dict[int, set] = defaultdict(set)
        self.dis_tgts: dict[int, set] = defaultdict(set)
        for r in td.to_dict("records"):
            self.tgt_dis[int(r["target_id"])].append(r)
            self.tgt_dis_set[int(r["target_id"])].add(int(r["disease_id"]))
            self.dis_tgts[int(r["disease_id"])].add(int(r["target_id"]))

    # ------------------------------------------------------------------ 派生属性
    def _derive(self) -> None:
        n_herbs = len(self.herbs)
        human = {tid for tid, r in self.targets.items() if bool(r.get("is_human"))}
        self.human_targets = human
        self.path_targets = {tid for tid in human if self.tgt_dis.get(tid)}
        for m, r in self.ingredients.items():
            tg = self.ing_tgts.get(m, set())
            r["n_herbs"] = len(self.ing_herbs.get(m, ()))
            r["n_targets"] = len(tg & human)
            r["n_path_targets"] = len(tg & self.path_targets)
            r["idf"] = math.log((n_herbs + 1) / (r["n_herbs"] + 1))
            mw = r.get("mw")
            code_like = bool(_CODE_NAME.match(str(r.get("en", ""))))
            small = mw is not None and not (isinstance(mw, float) and math.isnan(mw)) and mw < 120
            r["nonspecific"] = bool(code_like or small)
            # 口服类药性近似（替代 TCMSP 的 OB/DL 筛选）：Lipinski + Veber + 含环状结构（链状脂肪酸等 DL 极低）
            dl, smi = r.get("druglike"), r.get("smiles")
            if dl is None or (isinstance(dl, float) and math.isnan(dl)) or not isinstance(smi, str):
                r["druglike_score"] = 0.5
            else:
                cyclic = bool(re.search(r"\d", re.sub(r"\[[^\]]*\]", "", smi)))
                r["cyclic"] = cyclic
                r["druglike_score"] = float(bool(dl) and cyclic)
            r["display"] = r["cn"] if isinstance(r.get("cn"), str) and r["cn"] else r["en"]
        for tid, r in self.targets.items():
            r["n_ingredients"] = len(self.tgt_ings.get(tid, ()))
            r["n_diseases"] = len(self.tgt_dis.get(tid, ()))
            g = r.get("gene")
            r["symbol"] = g if isinstance(g, str) and g else None
        for did, r in self.diseases.items():
            r["n_targets"] = len(self.dis_tgts.get(did, ()))

        # 路径枚举用的预过滤表：人源靶点、成分非特异性小分子剔除
        it = self.it[self.it.target_id.isin(self.path_targets)]
        bad = {m for m, r in self.ingredients.items() if r["nonspecific"]}
        self.it_path = it[~it.mol_id.isin(bad)][["mol_id", "target_id"]].reset_index(drop=True)
        td = self.td.copy()
        td["ev"] = [EVIDENCE_SCORE.get(tr, 0.4) * (s if src == "Open Targets" else 1.0)
                    for tr, s, src in zip(td.tier, td.score, td.source)]
        self.td_path = td[["target_id", "disease_id", "source", "score", "tier", "ev", "dtype", "system"]]
        self.tgt_global_deg = {tid: len(ms) for tid, ms in self.tgt_ings.items()}
        self.dis_global_deg = {did: len(ts) for did, ts in self.dis_tgts.items()}

    # ------------------------------------------------------------------ 展示名
    def name(self, etype: str, eid) -> str:
        if etype == "herb":
            return self.herbs[eid]["cn"]
        if etype == "formula":
            return self.formulas[eid]["cn"]
        if etype == "ingredient":
            return self.ingredients[eid]["display"]
        if etype == "target":
            r = self.targets[int(eid)]
            return r["symbol"] or r["name"]
        if etype == "disease":
            return self.diseases[int(eid)]["cn"]
        return str(eid)

    def stats(self) -> dict:
        return {
            "herbs": len(self.herbs), "formulas": len(self.formulas), "ingredients": len(self.ingredients),
            "targets": len(self.targets), "diseases": len(self.diseases),
            "herb_ingredient": len(self.hi), "ingredient_target": len(self.it), "target_disease": len(self.td),
            "human_targets": len(self.human_targets), "path_targets": len(self.path_targets),
        }

    @cached_property
    def fingerprints(self) -> tuple[list[str], np.ndarray] | None:
        """成分 CACTVS 指纹矩阵（相似度智能体的结构检索使用）。"""
        from ..tools.apis import decode_cactvs
        ids, fps = [], []
        for m, r in self.ingredients.items():
            fp = r.get("fp")
            if isinstance(fp, str) and fp and not r["nonspecific"] and r["n_path_targets"] > 0:
                ids.append(m)
                fps.append(decode_cactvs(fp))
        if not ids:
            return None
        return ids, np.vstack(fps)


# ======================================================================
class KGView:
    """带遮蔽能力的图谱视图；智能体与工具只通过它访问图谱。"""

    def __init__(self, kg: TCMKG, masked_herbs: set[str] | frozenset = frozenset()):
        self.kg = kg
        self.masked = frozenset(masked_herbs)
        # 仅存在于被遮蔽药材中的成分也一并隐藏（真实“新药”场景下这些成分同样不在图谱中）
        cand = set().union(*(kg.herb_ings.get(h, set()) for h in self.masked)) if self.masked else set()
        self.hidden_ings = frozenset(m for m in cand if kg.ing_herbs.get(m, set()) <= self.masked)

    def ingredient_visible(self, mid: str) -> bool:
        return mid not in self.hidden_ings

    # ---------------- 基础查询 ----------------
    def herb(self, hid: str) -> dict | None:
        return None if hid in self.masked else self.kg.herbs.get(hid)

    def herb_ingredients(self, hid: str) -> set[str]:
        return set() if hid in self.masked else self.kg.herb_ings.get(hid, set())

    def ingredient_herbs(self, mid: str) -> set[str]:
        return {h for h in self.kg.ing_herbs.get(mid, ()) if h not in self.masked}

    def ingredient_targets(self, mid: str, path_only: bool = True) -> set[int]:
        if mid in self.hidden_ings:
            return set()
        tg = self.kg.ing_tgts.get(mid, set())
        return tg & (self.kg.path_targets if path_only else self.kg.human_targets)

    def target_diseases(self, tid: int, dtypes: tuple = ("common", "rare", "non_disease")) -> list[dict]:
        return [d for d in self.kg.tgt_dis.get(int(tid), []) if d["dtype"] in dtypes]

    def formula_components(self, fid: str) -> list[dict]:
        return [c for c in self.kg.formula_herbs.get(fid, []) if c["herb_id"] not in self.masked]

    def edge_exists(self, a_type: str, a, b_type: str, b) -> bool:
        if a_type == "herb" and b_type == "ingredient":
            return b in self.herb_ingredients(a)
        if a_type == "formula" and b_type == "ingredient":
            return any(b in self.herb_ingredients(c["herb_id"]) for c in self.formula_components(a))
        if a_type == "ingredient" and b_type == "target":
            return a not in self.hidden_ings and int(b) in self.kg.ing_tgts.get(a, set())
        if a_type == "target" and b_type == "disease":
            return int(b) in self.kg.tgt_dis_set.get(int(a), set())
        return False

    # ---------------- 候选通路枚举（生成智能体的核心工具） ----------------
    def candidate_paths(self, herb_weights: dict[str, float], extra_ingredients: dict[str, float] | None = None,
                        dtypes: tuple = ("common",)) -> pd.DataFrame:
        """枚举 药材→成分→靶点→疾病 的全部候选通路并计算排序特征。

        herb_weights: {herb_id: 权重}（单味药为 1；方剂按君臣佐使加权）
        extra_ingredients: {mol_id: 置信度}，泛化场景下由相似度智能体/LLM 推断出的成分（无药材来源）
        返回每行一条通路的 DataFrame，含特征列 f_*。
        """
        rows = []
        for h, w in herb_weights.items():
            for m in self.herb_ingredients(h):
                rows.append((h, m, float(w), 1.0))
        for m, c in (extra_ingredients or {}).items():
            if m in self.kg.ingredients and m not in self.hidden_ings:
                rows.append(("__inferred__", m, 1.0, float(c)))
        if not rows:
            return pd.DataFrame()
        hi = pd.DataFrame(rows, columns=["herb_id", "mol_id", "herb_w", "ing_conf"])
        # 排序键完全确定（含 ID），避免集合遍历顺序（字符串哈希随机化）影响结果复现
        hi = hi.sort_values(["herb_w", "ing_conf", "herb_id", "mol_id"], ascending=[False, False, True, True]).drop_duplicates("mol_id")
        p = hi.merge(self.kg.it_path, on="mol_id")
        p = p.merge(self.kg.td_path[self.kg.td_path.dtype.isin(dtypes)], on="target_id")
        if p.empty:
            return p
        p = p.sort_values(["mol_id", "target_id", "disease_id"]).reset_index(drop=True)
        return self._features(p)

    def _features(self, p: pd.DataFrame) -> pd.DataFrame:
        kg = self.kg
        ing = kg.ingredients
        # 药物内部的网络拓扑：多成分汇聚于同一靶点、多靶点汇聚于同一疾病（网络药理学“核心”判据）
        t_conv = p.groupby("target_id").mol_id.nunique()
        d_conv = p.groupby("disease_id").target_id.nunique()
        i_deg = p.groupby("mol_id").target_id.nunique()
        it_dis = p.groupby(["mol_id", "target_id"]).disease_id.nunique()
        p["n_t_conv"] = p.target_id.map(t_conv)
        p["n_d_conv"] = p.disease_id.map(d_conv)
        p["n_i_deg"] = p.mol_id.map(i_deg)

        def lognorm(s: pd.Series) -> pd.Series:
            mx = s.max()
            return np.log1p(s) / np.log1p(mx) if mx and mx > 0 else s * 0

        p["f_tgt_conv"] = lognorm(p.n_t_conv)
        p["f_dis_conv"] = lognorm(p.n_d_conv)
        p["f_ing_deg"] = lognorm(p.n_i_deg)
        p["f_ing_idf"] = p.mol_id.map(lambda m: ing[m]["idf"]) / math.log(len(kg.herbs) + 1)
        p["f_druglike"] = p.mol_id.map(lambda m: ing[m]["druglike_score"])
        p["f_td_ev"] = p.ev
        p["f_td_opentargets"] = (p.source == "Open Targets").astype(float)
        p["f_td_uniprot"] = (p.source == "UniProt").astype(float)
        p["f_tgt_pop"] = np.log1p(p.target_id.map(kg.tgt_global_deg)) / np.log1p(max(kg.tgt_global_deg.values()))
        p["f_dis_pop"] = np.log1p(p.disease_id.map(kg.dis_global_deg)) / np.log1p(max(kg.dis_global_deg.values()))
        p["f_herb_w"] = p.herb_w
        p["f_ing_conf"] = p.ing_conf
        p["f_it_spec"] = 1.0 / p.set_index(["mol_id", "target_id"]).index.map(it_dis).astype(float)
        return p


FEATURES = ["f_tgt_conv", "f_dis_conv", "f_ing_deg", "f_ing_idf", "f_druglike", "f_td_ev", "f_td_opentargets",
            "f_td_uniprot", "f_tgt_pop", "f_dis_pop", "f_herb_w", "f_ing_conf", "f_it_spec"]

# 未经训练时的默认权重（人工先验）；训练后由 data/resources/ranker_weights.json 覆盖
DEFAULT_WEIGHTS = {"bias": 0.0, "f_tgt_conv": 1.2, "f_dis_conv": 1.2, "f_ing_deg": 0.8, "f_ing_idf": 0.3,
                   "f_druglike": 0.4, "f_td_ev": 0.6, "f_td_opentargets": 0.2, "f_td_uniprot": 0.0,
                   "f_tgt_pop": 0.3, "f_dis_pop": 0.3, "f_herb_w": 0.5, "f_ing_conf": 0.5, "f_it_spec": 0.0}


def load_ranker_weights(stage: str = "kg") -> dict:
    path = RESOURCES_DIR / f"ranker_weights_{stage}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(DEFAULT_WEIGHTS)


def score_paths(p: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """线性打分（logit），权重来自训练集校准的逻辑回归或默认先验。"""
    w = weights or load_ranker_weights("kg")
    z = np.full(len(p), w.get("bias", 0.0))
    for f, v in w.items():
        if f != "bias" and f in p.columns:
            z = z + v * p[f].to_numpy(dtype=float)
    return pd.Series(z, index=p.index)


_KG_SINGLETON: TCMKG | None = None


def get_kg() -> TCMKG:
    """进程内单例（服务端与评测脚本共用，避免重复加载）。"""
    global _KG_SINGLETON
    if _KG_SINGLETON is None:
        _KG_SINGLETON = TCMKG()
    return _KG_SINGLETON
