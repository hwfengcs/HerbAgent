"""步骤 6b：导出测试集 Excel（含数据说明、分布统计）与统计 JSON。

输出：data/dataset/test.xlsx、data/dataset/dataset_stats.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import DATASET_DIR  # noqa: E402

SET_CN = {"seen": "已收录药物", "unseen": "未收录药物（遮蔽）", "formula": "中成药方剂"}
COLUMNS = [
    ("id", "编号", 15), ("setting", "评测场景", 14), ("question", "问题", 40), ("drug", "药物", 12),
    ("drug_type", "药物类型", 9), ("drug_category", "功效类别", 13), ("via_herb", "经由药材（方剂）", 12),
    ("ingredient", "活性成分", 16), ("ingredient_en", "成分英文名", 22), ("mol_id", "MOL_ID", 12),
    ("target", "靶点（基因）", 11), ("target_name", "靶点名称", 28), ("uniprot", "UniProt", 10),
    ("disease", "疾病", 14), ("disease_en", "疾病英文名", 24), ("disease_system", "疾病系统", 14),
    ("answer_path", "参考通路（药物→成分→靶点→疾病）", 40), ("chain", "证据链", 11), ("td_source", "靶点-疾病来源", 13),
    ("td_score", "关联评分", 9), ("lit_it", "成分-靶点文献数", 10), ("lit_ty", "靶点-疾病文献数", 10),
    ("tconv", "靶点汇聚度", 9), ("dconv", "疾病汇聚度", 9), ("reference_explanation", "参考解释", 70),
]
FIELD_DOC = [
    ("编号", "TCM4H-T0001 起，T=测试集"), ("评测场景", "已收录药物：药物在知识图谱中；未收录药物：评测时在图谱中遮蔽该药（考察泛化）；中成药方剂：经组成药材展开"),
    ("问题", "输入给问答系统的自然语言问题（5 种问法模板随机分配，同一药物的记录共享同一问题）"),
    ("药物 / 药物类型 / 功效类别", "药物名称；herb=单味药材，formula=中成药；功效类别为《中药学》教材分类（LLM 辅助标注）"),
    ("经由药材", "方剂记录中，活性成分所在的组成药材"),
    ("活性成分 / 成分英文名 / MOL_ID", "TCMSP 成分；中文名经 LLM 校对机器翻译错误"),
    ("靶点（基因） / 靶点名称 / UniProt", "人源靶点；基因符号与功能来自 UniProt"),
    ("疾病 / 疾病英文名 / 疾病系统", "常见/复杂疾病（已剔除罕见单基因病与非疾病条目）；疾病系统为 LLM 辅助标注"),
    ("参考通路", "基于图谱、网络核心性和标题/摘要共现构建的弱监督参考通路，不是经实验或临床证实的金标准"),
    ("证据链", "各跳证据等级：E1 药材-成分（TCMSP 文献报道）→ E4 成分-靶点（TCMSP 计算预测）→ E1/E2 靶点-疾病"),
    ("靶点-疾病来源 / 关联评分", "TCMSP / Open Targets（附关联评分）/ UniProt"),
    ("成分-靶点文献数 / 靶点-疾病文献数", "Europe PMC 标题/摘要共现文献数（入选条件：两者均 ≥1）"),
    ("靶点汇聚度 / 疾病汇聚度", "在该药网络中，作用于该靶点的成分数 / 汇聚到该疾病的靶点数（网络药理学核心性）"),
    ("参考解释", "基于证据模板生成。共现不证明直接结合、调控方向或疗效；解释中的‘防治’应理解为待验证的研究假设"),
]
RULES = [
    "数据来源：TCMSP 知识图谱（504 味药材、2 个中成药方剂）中的真实四跳通路。",
    "质量过滤：剔除溶剂/简单小分子（PDB 代码式名称或分子量<120）；剔除已知非类药成分（Lipinski/Veber + 环状结构，近似 TCMSP OB/DL 筛选）；仅保留人源靶点与常见/复杂疾病。",
    "文献佐证：成分-靶点、靶点-疾病两跳在 PubMed 标题/摘要中均至少共现 1 篇。",
    "网络核心性：靶点汇聚度与疾病汇聚度的平均分位数 ≥ 0.5；抽样时按核心性加权。",
    "分层抽样：按功效类别抽取药物，实际每药 1–6 条。同药内优先覆盖不同成分、疾病及疾病系统。成分≤10、靶点/疾病≤18 是软约束，候选不足时放宽；同名实体合并统计也可能超过上限。",
    "数据划分：训练/验证/测试按药物互斥；遮蔽评测的实际药物数以当次导出的数据统计为准。",
]


def flat(r: dict) -> dict:
    return {**r, "setting": SET_CN[r["setting"]], "chain": r["evidence"]["chain"],
            "td_source": r["evidence"]["target_disease_source"], "td_score": r["evidence"]["target_disease_score"],
            "lit_it": r["literature"]["ingredient_target_hits"], "lit_ty": r["literature"]["target_disease_hits"],
            "tconv": r["network"]["target_convergence"], "dconv": r["network"]["disease_convergence"],
            "drug_type": {"herb": "单味药材", "formula": "中成药"}[r["drug_type"]], "via_herb": r.get("via_herb") or ""}


def load(name):
    return [json.loads(x) for x in (DATASET_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    test, train, dev = load("test"), load("train"), load("dev")
    RULES[-1] = (f"数据划分：训练/验证/测试按药物互斥。实际遮蔽评测覆盖 {len({r['drug_id'] for r in test if r['setting'] == 'unseen'})} 味药物；"
                 "评测时隐藏该药及仅出现于该药的成分。")
    df = pd.DataFrame([flat(r) for r in test])[[c for c, _, _ in COLUMNS]]
    df.columns = [n for _, n, _ in COLUMNS]

    stats = {
        "n_records": len(test), "n_drugs": len({r["drug_id"] for r in test}),
        "n_categories": len({r["drug_category"] for r in test if r["drug_type"] == "herb"}),
        "n_disease_systems": len({r["disease_system"] for r in test}),
        "n_ingredients": len({r["mol_id"] for r in test}), "n_targets": len({r["target_id"] for r in test}),
        "n_diseases": len({r["disease"] for r in test}),
        "by_setting": dict(Counter(r["setting"] for r in test)),
        "by_category": dict(Counter(r["drug_category"] for r in test).most_common()),
        "by_disease_system": dict(Counter(r["disease_system"] for r in test).most_common()),
        "by_td_source": dict(Counter(r["evidence"]["target_disease_source"] for r in test).most_common()),
        "records_per_drug": dict(sorted(Counter(Counter(r["drug"] for r in test).values()).items())),
        "top_ingredients": Counter(r["ingredient"] for r in test).most_common(10),
        "top_targets": Counter(r["target"] for r in test).most_common(10),
        "top_diseases": Counter(r["disease"] for r in test).most_common(10),
        "train": {"n_records": len(train), "n_drugs": len({r["drug_id"] for r in train})},
        "dev": {"n_records": len(dev), "n_drugs": len({r["drug_id"] for r in dev})},
    }
    (DATASET_DIR / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

    path = DATASET_DIR / "test.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        wb = xw.book
        head = wb.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#1D1D1F", "valign": "vcenter",
                              "text_wrap": True, "font_name": "Microsoft YaHei", "font_size": 10, "border": 0})
        cell = wb.add_format({"valign": "top", "font_name": "Microsoft YaHei", "font_size": 10})
        wrap = wb.add_format({"valign": "top", "text_wrap": True, "font_name": "Microsoft YaHei", "font_size": 10})
        band = wb.add_format({"bg_color": "#F7F9F8"})
        df.to_excel(xw, sheet_name="测试集", index=False, startrow=1, header=False)
        ws = xw.sheets["测试集"]
        for j, (_, name, w) in enumerate(COLUMNS):
            ws.write(0, j, name, head)
            ws.set_column(j, j, w, wrap if w >= 28 else cell)
        ws.set_row(0, 30)
        ws.freeze_panes(1, 4)
        ws.autofilter(0, 0, len(df), len(COLUMNS) - 1)
        ws.conditional_format(1, 0, len(df), len(COLUMNS) - 1, {"type": "formula", "criteria": "=MOD(ROW(),2)=0", "format": band})

        ws2 = wb.add_worksheet("数据说明")
        title = wb.add_format({"bold": True, "font_size": 14, "font_name": "Microsoft YaHei"})
        bold = wb.add_format({"bold": True, "font_name": "Microsoft YaHei", "font_size": 10, "valign": "top"})
        ws2.write(0, 0, "四跳问答测试集：数据说明", title)
        ws2.write(1, 0, "规模", bold)
        ws2.write(1, 1, f"共 {stats['n_records']} 条记录，{stats['n_drugs']} 个药物（含 2 个中成药方剂），"
                        f"{stats['n_ingredients']} 种成分、{stats['n_targets']} 个靶点、{stats['n_diseases']} 种疾病。", wrap)
        ws2.write(3, 0, "构建规则", bold)
        labels = ["数据来源", "质量过滤", "文献共现", "网络核心性", "分层抽样", "数据划分"]
        for i, t in enumerate(RULES):
            ws2.write(4 + i, 0, f"{i + 1}. {labels[i]}", bold)
            ws2.write(4 + i, 1, t, wrap)
            ws2.set_row(4 + i, 58 if i == 4 else 42)
        r0 = 5 + len(RULES)
        ws2.write(r0, 0, "字段说明", bold)
        for i, (k, v) in enumerate(FIELD_DOC):
            ws2.write(r0 + 1 + i, 0, k, bold)
            ws2.write(r0 + 1 + i, 1, v, wrap)
            ws2.set_row(r0 + 1 + i, 30)
        ws2.set_row(0, 28)
        ws2.set_row(1, 28)
        ws2.set_column(0, 0, 34, wrap)
        ws2.set_column(1, 1, 110, wrap)

        ws3 = wb.add_worksheet("分布统计")
        row = 0
        for key, label in (("by_setting", "评测场景"), ("by_category", "功效类别"), ("by_disease_system", "疾病系统"),
                           ("by_td_source", "靶点-疾病证据来源"), ("records_per_drug", "每药记录数（条数: 药物数）")):
            ws3.write(row, 0, label, head)
            ws3.write(row, 1, "数量", head)
            for k, v in stats[key].items():
                row += 1
                ws3.write(row, 0, SET_CN.get(k, str(k)), cell)
                ws3.write(row, 1, v, cell)
            row += 2
        ws3.set_column(0, 0, 26)
        ws3.set_column(1, 1, 10)
    print(json.dumps({k: stats[k] for k in ("n_records", "n_drugs", "n_categories", "n_disease_systems", "n_ingredients")},
                     ensure_ascii=False), "->", path)
