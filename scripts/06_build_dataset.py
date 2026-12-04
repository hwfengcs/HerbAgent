"""步骤 6：构建“药物-活性成分-靶点-疾病”四跳问答数据集（训练 / 验证 / 测试）。

参考通路（金标准）的构建规则
----------------------------
1. 来源：TCMSP 知识图谱中的真实四跳通路（方剂经组成药材展开）；
2. 质量过滤：
   - 成分：剔除溶剂/简单小分子等非特异成分（PDB 代码式名称或分子量 < 120）；
   - 靶点：仅保留人源靶点；
   - 疾病：仅保留常见/复杂疾病（剔除罕见单基因病与“抗凝剂”等非疾病条目）；
   - 类药性：剔除已知非类药成分（Lipinski / Veber 规则 + 含环状结构，近似 TCMSP 的 OB/DL 筛选，排除链状脂肪酸等）；
3. 文献佐证：“成分-靶点”与“靶点-疾病”两跳在 PubMed 标题/摘要中均至少共现 1 篇（Europe PMC）；
4. 网络核心性：在该药的成分-靶点-疾病网络中，靶点汇聚度与疾病汇聚度的平均分位数 ≥ 0.5；
5. 抽样：在满足以上条件的通路中按核心性加权抽样，并施加多样性约束
   （同药内成分 / 疾病不重复且尽量覆盖不同疾病系统；全局限制同一成分 / 靶点 / 疾病的出现次数）。

数据划分（按药物互斥，避免信息泄漏）
------------------------------------
- 测试集 ≈ 500 条：按《中药学》功效类别分层抽样药物；
  * seen    ：药物在图谱中收录（考察检索、排序与解释能力）；
  * formula ：两个中成药方剂（麝香保心丸、芪参益气滴丸）；
  * unseen  ：评测时在图谱中遮蔽该药（考察泛化能力），且这些药不出现在训练集中；
- 训练集 / 验证集：其余药物（验证集占约 10%），用于排序权重校准与记忆范例。

输出：data/dataset/{train,dev,test}.jsonl、reference_pools.json（参考答案集）、split_drugs.json
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import DATASET_DIR  # noqa: E402
from herbagent.dataset_utils import LitCache, drug_pool  # noqa: E402
from herbagent.kg.graph import KGView, TCMKG  # noqa: E402

SEED = 20261017
TEST_SIZE = 500
MUST_INCLUDE = ["人参", "当归", "黄芪", "丹参", "三七", "甘草", "川芎", "黄连", "金银花", "柴胡", "麻黄", "葛根",
                "黄芩", "枸杞子", "茯苓", "白芍", "陈皮", "半夏", "红花", "大黄"]
SHOWCASE = {"人参": 4, "当归": 4, "黄芪": 4, "丹参": 4}   # 汇报重点药物，每味 4 条
FORMULA_PER = 6
N_UNSEEN_DRUGS = 40
PER_SEEN = (2, 3)            # 普通药物 2 条，随机部分药物补第 3 条以凑足 500
GLOBAL_CAP = {"ingredient": 10, "target": 18, "disease": 18}
TEMPLATES = [
    "{drug}的作用机制是什么？请给出“药物-活性成分-靶点-疾病”四跳通路并加以解释。",
    "请解析{drug}可能通过哪些活性成分作用于哪些靶点，进而影响哪些疾病。",
    "{drug}治疗疾病的分子机制是怎样的？请以“药物-成分-靶点-疾病”通路的形式回答。",
    "从网络药理学角度，分析{drug}的作用通路（药物→活性成分→靶点→疾病）。",
    "{drug}发挥药效的物质基础和作用靶点是什么？可能与哪些疾病相关？",
]


def sample_paths(pool: pd.DataFrame, k: int, rng: random.Random, gcount: dict) -> list:
    """核心性加权抽样 + 多样性约束。"""
    picked, ings, dis, systems = [], set(), set(), set()
    rows = list(pool.sort_values(["mol_id", "target_id", "disease_id"]).itertuples())
    # Efraimidis-Spirakis 加权无放回抽样：key = u^(1/w)，按 key 降序即为抽样顺序
    order = sorted(range(len(rows)), key=lambda i: -(rng.random() ** (1.0 / math.exp(3 * rows[i].core))))
    for strict in (True, False):
        for i in order:
            r = rows[i]
            if len(picked) >= k:
                return picked
            if r in picked:
                continue
            if gcount["ingredient"][r.mol_id] >= GLOBAL_CAP["ingredient"] or \
                    gcount["target"][int(r.target_id)] >= GLOBAL_CAP["target"] or \
                    gcount["disease"][int(r.disease_id)] >= GLOBAL_CAP["disease"]:
                continue
            if r.mol_id in ings or int(r.disease_id) in dis:
                continue
            if strict and r.system in systems:
                continue
            picked.append(r)
            ings.add(r.mol_id)
            dis.add(int(r.disease_id))
            systems.add(r.system)
    return picked


def make_record(kg: TCMKG, lit: LitCache, r, drug: dict, setting: str, split: str, question: str) -> dict:
    ing, tgt, dis = kg.ingredients[r.mol_id], kg.targets[int(r.target_id)], kg.diseases[int(r.disease_id)]
    via = kg.herbs[r.herb_id]["cn"] if drug["type"] == "formula" else None
    lit_it, pap_it = lit.get_it(r.mol_id, int(r.target_id))
    lit_ty, pap_ty = lit.get_ty(int(r.target_id), int(r.disease_id))
    src = {"TCMSP_original": "TCMSP", "Open Targets": "Open Targets", "UniProt": "UniProt"}[r.source]
    sym = tgt.get("symbol") or tgt["name"]
    path = f"{drug['name']} → {ing['display']} → {sym} → {dis['cn']}"
    via_txt = f"经组成药材{via}" if via else ""
    func = (tgt.get("function") or "").split(".")[0]
    explanation = (
        f"{drug['name']}{via_txt}含有活性成分{ing['display']}（{ing['en']}；TCMSP 文献报道，E1）。"
        f"{ing['display']}经 TCMSP 计算预测可作用于靶点 {sym}（{tgt['cn']}；E4），二者在 PubMed 摘要中共现 {lit_it} 篇。"
        f"{sym}与{dis['cn']}（{dis['en']}）存在关联（{src}，{r.tier}{'，score=' + format(r.score, '.2f') if src == 'Open Targets' else ''}），"
        f"二者共现文献 {lit_ty} 篇。在{drug['name']}的作用网络中，{sym} 被 {int(r.n_t_conv)} 个成分共同作用，"
        f"{dis['cn']}汇聚了 {int(r.n_d_conv)} 个靶点，提示{drug['name']}可能通过{ing['display']}调控 {sym}"
        f"{'（' + func[:60] + '）' if func else ''}参与{dis['cn']}的防治。")
    return {
        "id": None, "split": split, "setting": setting, "question": question,
        "drug": drug["name"], "drug_id": drug["id"], "drug_type": drug["type"], "drug_pinyin": drug.get("pinyin"),
        "drug_latin": drug.get("en"), "drug_category": drug.get("category"),
        "via_herb": via,
        "ingredient": ing["display"], "ingredient_en": ing["en"], "mol_id": r.mol_id,
        "target": sym, "target_name": tgt["name"], "target_cn": tgt["cn"], "target_id": int(r.target_id),
        "uniprot": tgt.get("accession") or tgt.get("uniprot"),
        "disease": dis["cn"], "disease_en": dis["en"], "disease_id": int(r.disease_id), "disease_system": dis["system"],
        "answer_path": path,
        "evidence": {"herb_ingredient": "E1", "ingredient_target": "E4", "target_disease": r.tier,
                     "target_disease_source": src, "target_disease_score": round(float(r.score), 3),
                     "chain": f"E1→E4→{r.tier}"},
        "literature": {"ingredient_target_hits": lit_it, "target_disease_hits": lit_ty,
                       "examples": [x for x in (pap_it[:1] + pap_ty[:1]) if x]},
        "network": {"target_convergence": int(r.n_t_conv), "disease_convergence": int(r.n_d_conv),
                    "core_percentile": round(float(r.core), 3)},
        "reference_explanation": explanation,
    }


def main():
    rng = random.Random(SEED)
    kg = TCMKG()
    view = KGView(kg)
    lit = LitCache(kg)
    print("literature cache:", len(lit.it), "it /", len(lit.ty), "ty", flush=True)

    # ---------------- 1. 每味药的参考通路池 ----------------
    pools, drugs = {}, {}
    for hid, h in kg.herbs.items():
        pool = drug_pool(view, lit, {hid: 1.0})
        drugs[hid] = {"id": hid, "name": h["cn"], "type": "herb", "pinyin": h["pinyin"], "en": h["en"],
                      "category": h["category"]}
        pools[hid] = pool
    for fid, f in kg.formulas.items():
        hw = {c["herb_id"]: c["weight"] for c in kg.formula_herbs[fid]}
        pools[fid] = drug_pool(view, lit, hw)
        drugs[fid] = {"id": fid, "name": f["cn"], "type": "formula", "pinyin": f["pinyin"], "en": f["en"],
                      "category": "中成药"}
    sizes = {d: len(p) for d, p in pools.items()}
    eligible = [d for d, n in sizes.items() if n >= 3]
    print("eligible drugs:", len(eligible), "/", len(pools), flush=True)

    # ---------------- 2. 药物划分（分层） ----------------
    formula_ids = list(kg.formulas)
    formula_herbs = sorted({c["herb_id"] for fid in formula_ids for c in kg.formula_herbs[fid]})
    name2id = {drugs[d]["name"]: d for d in drugs}
    must = [name2id[n] for n in MUST_INCLUDE if n in name2id and name2id[n] in eligible]
    herbs_elig = [d for d in eligible if drugs[d]["type"] == "herb"]
    by_cat = defaultdict(list)
    for d in herbs_elig:
        by_cat[drugs[d]["category"]].append(d)
    # unseen：从非重点、非方剂组成的药物中按类别分层抽取
    unseen_pool = [d for d in herbs_elig if d not in must and d not in formula_herbs]
    unseen = []
    cats = sorted(by_cat, key=lambda c: -len(by_cat[c]))
    while len(unseen) < min(N_UNSEEN_DRUGS, len(unseen_pool)):
        for c in cats:
            cand = [d for d in by_cat[c] if d in unseen_pool and d not in unseen]
            if cand and len(unseen) < N_UNSEEN_DRUGS:
                unseen.append(rng.choice(cand))
    # seen：重点药物 + 方剂组成药材 + 按类别比例抽样
    seen = list(dict.fromkeys(must + [h for h in formula_herbs if h in eligible]))
    n_seen_target = 185
    total = len(herbs_elig)
    for c in cats:
        quota = max(2, round(n_seen_target * len(by_cat[c]) / total))
        cand = [d for d in by_cat[c] if d not in seen and d not in unseen]
        rng.shuffle(cand)
        have = sum(1 for d in seen if drugs[d]["category"] == c)
        seen += cand[:max(0, quota - have)]
    test_drugs = set(seen) | set(unseen) | set(formula_ids)
    train_drugs = [d for d in herbs_elig if d not in test_drugs]
    rng.shuffle(train_drugs)
    n_dev = max(20, len(train_drugs) // 10)
    dev_drugs, train_drugs = train_drugs[:n_dev], train_drugs[n_dev:]
    print(f"seen={len(seen)} unseen={len(unseen)} formula={len(formula_ids)} train={len(train_drugs)} dev={len(dev_drugs)}")

    # ---------------- 3. 抽样参考通路 ----------------
    gcount = {"ingredient": Counter(), "target": Counter(), "disease": Counter()}

    def take(d, k, setting, split):
        rows = sample_paths(pools[d], k, rng, gcount)
        q = rng.choice(TEMPLATES).format(drug=drugs[d]["name"])
        recs = []
        for r in rows:
            gcount["ingredient"][r.mol_id] += 1
            gcount["target"][int(r.target_id)] += 1
            gcount["disease"][int(r.disease_id)] += 1
            recs.append(make_record(kg, lit, r, drugs[d], setting, split, q))
        return recs

    test = []
    for fid in formula_ids:
        test += take(fid, FORMULA_PER, "formula", "test")
    for d in unseen:
        test += take(d, 2, "unseen", "test")
    seen_order = sorted(seen, key=lambda d: (drugs[d]["name"] not in SHOWCASE, rng.random()))
    for d in seen_order:
        test += take(d, SHOWCASE.get(drugs[d]["name"], PER_SEEN[0]), "seen", "test")
    # 补齐到 TEST_SIZE：随机为普通 seen 药物追加第 3 条（不重复已选通路）
    extra = [d for d in seen_order if drugs[d]["name"] not in SHOWCASE]
    rng.shuffle(extra)
    for d in extra:
        if len(test) >= TEST_SIZE:
            break
        have = {(r["mol_id"], r["target_id"], r["disease_id"]) for r in test if r["drug_id"] == d}
        rest = pools[d][[(m, int(t), int(y)) not in have and m not in {k[0] for k in have}
                         for m, t, y in zip(pools[d].mol_id, pools[d].target_id, pools[d].disease_id)]]
        if rest.empty:
            continue
        q = next((r["question"] for r in test if r["drug_id"] == d), None)
        if q is None:  # 受全局多样性上限影响未抽到记录的药物不再补位
            continue
        rows = sample_paths(rest, 1, rng, gcount)
        for r in rows:
            gcount["ingredient"][r.mol_id] += 1
            gcount["target"][int(r.target_id)] += 1
            gcount["disease"][int(r.disease_id)] += 1
            test.append(make_record(kg, lit, r, drugs[d], "seen", "test", q))
    test = test[:TEST_SIZE]
    order_key = {d: i for i, d in enumerate(formula_ids + seen_order + unseen)}
    test.sort(key=lambda r: (order_key.get(r["drug_id"], 9999), r["disease_system"]))
    print("test records:", len(test), flush=True)

    # 训练 / 验证：每味药最多 6 条（全局计数独立，避免挤占测试集）
    gcount = {"ingredient": Counter(), "target": Counter(), "disease": Counter()}
    GLOBAL_CAP.update({"ingredient": 60, "target": 120, "disease": 120})
    train = [r for d in train_drugs for r in take(d, 6, "train", "train")]
    dev = [r for d in dev_drugs for r in take(d, 4, "dev", "dev")]

    for prefix, recs in (("T", test), ("R", train), ("V", dev)):
        for i, r in enumerate(recs, 1):
            r["id"] = f"TCM4H-{prefix}{i:04d}"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for name, recs in (("test", test), ("train", train), ("dev", dev)):
        with (DATASET_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    split_info = {"seen": sorted(drugs[d]["name"] for d in seen), "unseen": sorted(drugs[d]["name"] for d in unseen),
                  "formula": [drugs[d]["name"] for d in formula_ids],
                  "unseen_ids": sorted(unseen), "train": sorted(drugs[d]["name"] for d in train_drugs),
                  "dev": sorted(drugs[d]["name"] for d in dev_drugs), "pool_sizes": {drugs[d]["name"]: n for d, n in sizes.items()}}
    (DATASET_DIR / "split_drugs.json").write_text(json.dumps(split_info, ensure_ascii=False, indent=1), encoding="utf-8")
    # 参考答案集：测试 / 验证药物的全部“文献佐证核心通路”（一药多机制，用于计算参考集精确率）
    ref = {}
    for d in sorted({r["drug_id"] for r in test + dev}):
        pl = pools[d]
        ref[d] = [[m, int(t), int(y)] for m, t, y in zip(pl.mol_id, pl.target_id, pl.disease_id)]
    (DATASET_DIR / "reference_pools.json").write_text(json.dumps(ref), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in (("test", test), ("train", train), ("dev", dev))}))


if __name__ == "__main__":
    main()
