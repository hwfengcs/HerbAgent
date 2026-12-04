"""评测模块。

指标定义
--------
设测试记录的参考通路为 g=(药物 d, 成分 i, 靶点 t, 疾病 y)，系统针对药物 d 输出有序通路列表 P（取前 8 条）。

记录级（record-level）：
- Path-Hit@k (k=1,3,5,8)：前 k 条中存在与 g 完全一致的通路（成分、靶点、疾病三者均匹配）；
- Ingredient/Target/Disease-Hit@8：g 的成分 / 靶点 / 疾病出现在前 8 条输出中；
- IT-Hit@8 / TD-Hit@8：“成分-靶点”对、“靶点-疾病”对出现在前 8 条中；
- MRR@8：参考通路在输出中的倒数排名；
- Recall@50：参考通路出现在系统完整候选排序前 50 名（仅对提供完整排序的系统）。

查询级（drug-level）：
- Ref-Precision@8：输出通路属于该药“文献佐证核心通路”参考答案集（reference_pools.json）的比例——
  一味药往往有数百条成立的机制通路，测试记录只是其中的抽样代表，故以参考答案集衡量输出的正确性；
- Validity@8：输出通路中“三跳均在知识图谱中成立”的比例（反映幻觉程度）；
- 各跳成立率、实体可链接率（grounding）、多样性（不同成分/靶点/疾病系统数）；
- 效率：延迟、LLM 调用次数、token、费用。

实体等价：同名实体视为同一实体（如“Cancer”与“Cancer, unspecific”均为“癌症”），
成分按标准化英文名、靶点按基因符号、疾病按标准化中文名比较；名称型输出（ReAct / 纯 LLM）先经实体链接。
"""
from __future__ import annotations

import re
from statistics import mean

from .kg.graph import TCMKG, KGView
from .kg.linker import EntityLinker, norm

K = 8


def _norm_ing(s: str) -> str:
    return re.sub(r"[\s\-_()（）\[\],'′]+", "", str(s).lower().replace("_qt", ""))


class Evaluator:
    def __init__(self, kg: TCMKG, ref_pools: dict | None = None):
        self.kg = kg
        self.view = KGView(kg)
        self.linker = EntityLinker(self.view)
        self._cache: dict = {}
        # 参考答案集（按规范化键存储，同名实体等价）
        self.ref = {d: {(self.ing_key(m), self.tgt_key(t), self.dis_key(y)) for m, t, y in paths}
                    for d, paths in (ref_pools or {}).items()}

    # ------------------------------------------------------------------ 规范化键
    def ing_key(self, mid: str) -> str:
        return _norm_ing(self.kg.ingredients[mid]["en"])

    def tgt_key(self, tid: int) -> str:
        t = self.kg.targets[int(tid)]
        return (t.get("symbol") or t["name"]).upper()

    def dis_key(self, did: int) -> str:
        return norm(self.kg.diseases[int(did)]["cn"])

    def _resolve(self, etype: str, value) -> tuple[set, set]:
        """返回 (候选 ID 集合, 规范化键集合)。value 可以是 {'id':…} 或名称字符串。"""
        if isinstance(value, dict) and value.get("id") is not None:
            ids = {value["id"] if etype == "ingredient" else int(value["id"])}
        else:
            name = value.get("name") if isinstance(value, dict) else value
            key = (etype, str(name))
            if key not in self._cache:
                hits = self.linker.search(str(name or ""), types=(etype,), k=8)
                ids = {h["id"] for h in hits if h["score"] >= 0.85}
                self._cache[key] = ids
            ids = self._cache[key]
        fn = {"ingredient": self.ing_key, "target": self.tgt_key, "disease": self.dis_key}[etype]
        keys = {fn(i) for i in ids}
        if not isinstance(value, dict) and value:   # 名称型输出：原始名称本身也作为一个键
            keys.add(_norm_ing(value) if etype == "ingredient" else (str(value).upper() if etype == "target" else norm(value)))
        return ids, keys

    def drug_herbs(self, rec: dict) -> set:
        if rec["drug_type"] == "formula":
            return {c["herb_id"] for c in self.kg.formula_herbs[rec["drug_id"]]}
        return {rec["drug_id"]}

    def path_validity(self, herbs: set, ing_ids: set, tgt_ids: set, dis_ids: set) -> dict:
        h1 = {m for m in ing_ids if any(m in self.kg.herb_ings.get(h, ()) for h in herbs)}
        h2 = {(m, t) for m in ing_ids for t in tgt_ids if t in self.kg.ing_tgts.get(m, ())}
        h3 = {(t, y) for t in tgt_ids for y in dis_ids if y in self.kg.tgt_dis_set.get(t, ())}
        valid = any((m in h1) and ((m, t) in h2) and ((t, y) in h3) for m in ing_ids for t in tgt_ids for y in dis_ids)
        return {"drug_ingredient": bool(h1), "ingredient_target": bool(h2), "target_disease": bool(h3), "valid": valid}

    # ------------------------------------------------------------------ 评测一个药物
    def evaluate_drug(self, records: list[dict], result: dict) -> tuple[list[dict], dict]:
        paths = (result.get("answer") or {}).get("paths", [])[:K]
        herbs = self.drug_herbs(records[0])
        resolved = []
        for p in paths:
            ii, ik = self._resolve("ingredient", p.get("ingredient"))
            ti, tk = self._resolve("target", p.get("target"))
            di, dk = self._resolve("disease", p.get("disease"))
            resolved.append({"ing": ik, "tgt": tk, "dis": dk, "ids": (ii, ti, di),
                             "validity": self.path_validity(herbs, ii, ti, di)})
        rec_rows = []
        for g in records:
            gi, gt, gd = self.ing_key(g["mol_id"]), self.tgt_key(g["target_id"]), self.dis_key(g["disease_id"])
            match = [(gi in r["ing"]) and (gt in r["tgt"]) and (gd in r["dis"]) for r in resolved]
            first = next((i for i, m in enumerate(match) if m), None)
            row = {"id": g["id"], "drug": g["drug"], "setting": g["setting"], "drug_category": g["drug_category"],
                   "disease_system": g["disease_system"]}
            for k in (1, 3, 5, 8):
                row[f"path_hit@{k}"] = float(first is not None and first < k)
            row["ingredient_hit@8"] = float(any(gi in r["ing"] for r in resolved))
            row["target_hit@8"] = float(any(gt in r["tgt"] for r in resolved))
            row["disease_hit@8"] = float(any(gd in r["dis"] for r in resolved))
            row["it_hit@8"] = float(any(gi in r["ing"] and gt in r["tgt"] for r in resolved))
            row["td_hit@8"] = float(any(gt in r["tgt"] and gd in r["dis"] for r in resolved))
            row["mrr@8"] = 1.0 / (first + 1) if first is not None else 0.0
            ranked = result.get("ranked_all")
            if ranked:
                keys = [(self.ing_key(r["mol_id"]), self.tgt_key(r["target_id"]), self.dis_key(r["disease_id"]))
                        for r in ranked[:50]]
                row["recall@50"] = float((gi, gt, gd) in keys)
            rec_rows.append(row)

        n = len(resolved)
        ref = self.ref.get(records[0]["drug_id"], set())
        in_ref = [any(k in ref for k in ((i, t, y) for i in r["ing"] for t in r["tgt"] for y in r["dis"])) for r in resolved]
        usage = result.get("usage") or {}
        drug_row = {
            "drug": records[0]["drug"], "setting": records[0]["setting"], "n_paths": n,
            "ref_precision@8": mean(in_ref) if n else 0.0,
            "validity@8": mean([r["validity"]["valid"] for r in resolved]) if n else 0.0,
            "hop_drug_ingredient": mean([r["validity"]["drug_ingredient"] for r in resolved]) if n else 0.0,
            "hop_ingredient_target": mean([r["validity"]["ingredient_target"] for r in resolved]) if n else 0.0,
            "hop_target_disease": mean([r["validity"]["target_disease"] for r in resolved]) if n else 0.0,
            "grounding": mean([float(bool(r["ids"][0]) and bool(r["ids"][1]) and bool(r["ids"][2])) for r in resolved]) if n else 0.0,
            "n_unique_ingredients": len({frozenset(r["ing"]) for r in resolved}),
            "n_unique_targets": len({frozenset(r["tgt"]) for r in resolved}),
            "latency_s": result.get("latency_s", 0.0), "llm_calls": usage.get("calls", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": usage.get("reasoning_tokens", 0), "cost_usd": usage.get("cost_usd", 0.0),
            "tool_calls": sum((result.get("tool_stats") or {}).values()),
        }
        return rec_rows, drug_row


def aggregate(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] is not None]
        out[k] = round(mean(vals), 4) if vals else None
    out["n"] = len(rows)
    return out


RECORD_METRICS = ["path_hit@1", "path_hit@3", "path_hit@5", "path_hit@8", "mrr@8", "ingredient_hit@8",
                  "target_hit@8", "disease_hit@8", "it_hit@8", "td_hit@8", "recall@50"]
DRUG_METRICS = ["ref_precision@8", "validity@8", "hop_drug_ingredient", "hop_ingredient_target", "hop_target_disease", "grounding",
                "n_paths", "n_unique_ingredients", "n_unique_targets", "latency_s", "llm_calls", "prompt_tokens",
                "completion_tokens", "reasoning_tokens", "cost_usd", "tool_calls"]
