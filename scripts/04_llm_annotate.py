"""步骤 4：LLM 辅助标注与名称校对（deepseek-flash，快思考模式，结果缓存可复现）。

1. 药材功效分类：按《中药学》教材体系把 504 味药材归入 20 个功效类别（用于测试集分层抽样）；
2. 疾病标注：系统分类（肿瘤/心脑血管/神经精神…）、类型（常见复杂病 / 罕见遗传病 / 非疾病条目），并校对中文名；
3. 成分中文名校对：修正机器翻译错误（如 DLA→“深度学习加速器”、EIC→“东印度公司”这类缩写误译）；
4. 靶点中文名校对：同上。

输出 data/processed/annot/*.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import CACHE_DIR, PROCESSED_DIR  # noqa: E402
from herbagent.llm import LLMClient, Usage  # noqa: E402

KG = PROCESSED_DIR / "kg"
OUT = PROCESSED_DIR / "annot"
OUT.mkdir(parents=True, exist_ok=True)
llm = LLMClient(cache_path=CACHE_DIR / "llm_annot_cache.sqlite")
usage = Usage()

HERB_CATS = ["解表药", "清热药", "泻下药", "祛风湿药", "化湿药", "利水渗湿药", "温里药", "理气药", "消食药", "驱虫药",
             "止血药", "活血化瘀药", "化痰止咳平喘药", "安神药", "平肝息风药", "开窍药", "补虚药", "收涩药",
             "涌吐药", "攻毒杀虫止痒药"]
DIS_SYSTEMS = ["肿瘤", "心脑血管疾病", "神经与精神疾病", "内分泌与代谢疾病", "免疫与炎症性疾病", "感染性疾病",
               "呼吸系统疾病", "消化系统疾病", "泌尿生殖系统疾病", "骨骼肌肉疾病", "皮肤疾病", "血液疾病",
               "眼耳鼻喉疾病", "疼痛与症状", "遗传与先天性疾病", "其他"]


def run_batches(items: list[dict], size: int, fn) -> list:
    batches = [items[i:i + size] for i in range(0, len(items), size)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(fn, batches))
    return [x for r in results for x in r]


# ---------------------------------------------------------------- 1. 药材分类
def herb_batch(batch):
    sys_p = ("你是资深中药学专家。请按《中药学》（全国中医药行业高等教育规划教材）的功效分类体系，"
             f"把每味药材归入且仅归入以下类别之一：{'、'.join(HERB_CATS)}。"
             "若为动物药、矿物药、树脂等也按其主要功效归类；无法归类时选最接近的类别。"
             '只输出 JSON：{"items":[{"id":"H001","category":"类别"}]}')
    user = json.dumps(batch, ensure_ascii=False)
    data = llm.chat_json([{"role": "system", "content": sys_p}, {"role": "user", "content": user}], mode="fast",
                         usage=usage, temperature=0)
    return [x for x in data.get("items", []) if x.get("category") in HERB_CATS]


# ---------------------------------------------------------------- 2. 疾病标注
def disease_batch(batch):
    sys_p = ("你是临床医学与医学术语专家。对每个疾病条目给出：\n"
             f"1) system：所属系统，取值之一：{'、'.join(DIS_SYSTEMS)}；\n"
             "2) type：common=常见病/多基因复杂疾病（如糖尿病、高血压、乳腺癌、哮喘、阿尔茨海默病、类风湿关节炎）；"
             "rare=罕见病/单基因遗传病（尤其名称带编号亚型的，如 Osteogenesis imperfecta 8）；"
             "non_disease=非疾病条目（药理作用、症状表型、生理过程、检测指标等，如 Anticoagulant、Analgesia）；\n"
             "3) cn：规范的中文医学术语；若现有中文名正确则原样返回。\n"
             '只输出 JSON：{"items":[{"id":1,"system":"…","type":"common","cn":"…"}]}')
    data = llm.chat_json([{"role": "system", "content": sys_p},
                          {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}],
                         mode="fast", usage=usage, temperature=0)
    return [x for x in data.get("items", []) if x.get("system") in DIS_SYSTEMS]


# ---------------------------------------------------------------- 3/4. 名称校对（只返回需要修改的条目）
def name_fix_batch(kind: str):
    def fn(batch):
        sys_p = (f"你是药物化学与生物医学术语专家。下面是{kind}的英文名(en)与机器翻译的中文名(cn)。"
                 "请找出中文名明显错误的条目并给出正确中文名，常见错误包括：把化学缩写/PDB配体代码当成普通词翻译"
                 "（如 IPA 译成“国际音标”、DLA 译成“深度学习加速器”、PPI 译成“生产者价格指数”）、音译错误、语义完全不符。"
                 "若英文名是缩写代码而你能确定其化学实体，给出该化学物的中文名；若无法确定，cn 填英文原名。"
                 "长 IUPAC 系统名、基本正确或只是措辞差异的，不要返回。\n"
                 '只输出 JSON：{"fixes":[{"id":"…","cn":"正确中文名"}]}，没有需要修改的返回 {"fixes":[]}')
        data = llm.chat_json([{"role": "system", "content": sys_p},
                              {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}],
                             mode="fast", usage=usage, temperature=0)
        return data.get("fixes", [])
    return fn


if __name__ == "__main__":
    herbs = pd.read_parquet(KG / "herbs.parquet")
    he = pd.read_parquet(KG / "herb_efficacy.parquet")
    eff = he.groupby("herb_id").cn.apply(lambda s: "、".join(s.dropna().unique()[:8])).to_dict()
    items = [{"id": r.herb_id, "name": r.cn, "latin": r.en, "efficacy": eff.get(r.herb_id, "")} for r in herbs.itertuples()]
    res = run_batches(items, 60, herb_batch)
    cats = {x["id"]: x["category"] for x in res}
    (OUT / "herb_category.json").write_text(json.dumps(cats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("herb categories:", len(cats), pd.Series(cats).value_counts().to_dict(), flush=True)

    diseases = pd.read_parquet(KG / "diseases.parquet")
    td = pd.read_parquet(KG / "target_disease.parquet")
    used = diseases[diseases.disease_id.isin(td.disease_id)]
    items = [{"id": int(r.disease_id), "en": r.en, "cn": r.cn} for r in used.itertuples()]
    res = run_batches(items, 50, disease_batch)
    dis = {str(x["id"]): {"system": x["system"], "type": x.get("type", "common"), "cn": x.get("cn")} for x in res}
    (OUT / "disease_annot.json").write_text(json.dumps(dis, ensure_ascii=False, indent=1), encoding="utf-8")
    print("diseases:", len(dis), "/", len(items), pd.Series([v["type"] for v in dis.values()]).value_counts().to_dict(), flush=True)

    ings = pd.read_parquet(KG / "ingredients.parquet")
    it = pd.read_parquet(KG / "ingredient_target.parquet")
    used = ings[ings.mol_id.isin(it.mol_id)]
    items = [{"id": r.mol_id, "en": r.en, "cn": r.cn} for r in used.itertuples()]
    fixes = run_batches(items, 100, name_fix_batch("天然产物化学成分"))
    ing_fix = {x["id"]: x["cn"] for x in fixes if x.get("id") and x.get("cn")}
    (OUT / "ingredient_cn_fix.json").write_text(json.dumps(ing_fix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ingredient name fixes:", len(ing_fix), flush=True)

    targets = pd.read_parquet(KG / "targets.parquet")
    used = targets[targets.target_id.isin(it.target_id) & targets.is_human]
    items = [{"id": str(r.target_id), "en": r.name, "cn": r.cn} for r in used.itertuples()]
    fixes = run_batches(items, 100, name_fix_batch("人类蛋白靶点"))
    tgt_fix = {x["id"]: x["cn"] for x in fixes if x.get("id") and x.get("cn")}
    (OUT / "target_cn_fix.json").write_text(json.dumps(tgt_fix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("target name fixes:", len(tgt_fix), flush=True)
    print("LLM usage:", usage.to_dict())
