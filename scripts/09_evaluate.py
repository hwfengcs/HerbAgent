"""步骤 9：计算评测指标（总体 / 按 setting / 按药物功效类别），输出到 experiments/results/。

    python scripts/09_evaluate.py                # 评测 experiments/runs 下的全部运行
    python scripts/09_evaluate.py mas react      # 只评测指定运行
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import DATASET_DIR, EXPERIMENTS_DIR  # noqa: E402
from herbagent.dataset_utils import load_test_groups  # noqa: E402
from herbagent.evaluation import DRUG_METRICS, RECORD_METRICS, Evaluator, aggregate  # noqa: E402
from herbagent.kg.graph import get_kg  # noqa: E402

RUNS = EXPERIMENTS_DIR / "runs"
RES = EXPERIMENTS_DIR / "results"


def evaluate_run(ev: Evaluator, run: str, groups, source: str | None = None) -> dict | None:
    d = RUNS / (source or run)
    files = {p.stem: p for p in d.glob("*.json") if not p.name.startswith("_")}
    if not files:
        return None
    recs, drugs = [], []
    for drug_id, records in groups.items():
        if drug_id not in files:
            continue
        result = json.loads(files[drug_id].read_text(encoding="utf-8"))
        r_rows, d_row = ev.evaluate_drug(records, result)
        for r in r_rows:
            r["run"] = run
        d_row["run"] = run
        recs += r_rows
        drugs.append(d_row)
    if not drugs:
        return None
    rdf, ddf = pd.DataFrame(recs), pd.DataFrame(drugs)
    RES.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(RES / f"{run}_records.csv", index=False, encoding="utf-8-sig")
    ddf.to_csv(RES / f"{run}_drugs.csv", index=False, encoding="utf-8-sig")
    out = {"overall": {**aggregate(recs, RECORD_METRICS), **{f"q_{k}": v for k, v in aggregate(drugs, DRUG_METRICS).items()}}}
    for s in sorted(rdf.setting.unique()):
        out[s] = {**aggregate([r for r in recs if r["setting"] == s], RECORD_METRICS),
                  **{f"q_{k}": v for k, v in aggregate([x for x in drugs if x["setting"] == s], DRUG_METRICS).items()}}
    out["by_category"] = {c: aggregate([r for r in recs if r["drug_category"] == c], ["path_hit@8", "it_hit@8", "td_hit@8",
                                                                                       "disease_hit@8"])
                          for c in sorted(rdf.drug_category.dropna().unique())}
    out["cost_total_usd"] = round(float(ddf.cost_usd.sum()), 4)
    out["n_drugs"] = len(drugs)
    out["drug_ids"] = [drug_id for drug_id in groups if drug_id in files]
    out["source_run"] = source or run
    return out


def main():
    kg = get_kg()
    ref_path = DATASET_DIR / "reference_pools.json"
    ev = Evaluator(kg, json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None)
    test_groups, dev_groups = load_test_groups(), load_test_groups(DATASET_DIR / "dev.jsonl")
    runs = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if p.is_dir())
    path = RES / "metrics.json"
    allm = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for run in runs:
        m = evaluate_run(ev, run, dev_groups if run.startswith("dev_") else test_groups)
        if m:
            allm[run] = m
            o = m["overall"]
            print(f"{run:24s} drugs={m['n_drugs']:3d} RefP@8={o['q_ref_precision@8']} PathHit@8={o['path_hit@8']} MRR={o['mrr@8']} "
                  f"Ing={o['ingredient_hit@8']} Tgt={o['target_hit@8']} Dis={o['disease_hit@8']} "
                  f"Valid={o['q_validity@8']} Lat={o['q_latency_s']}s Cost=${m['cost_total_usd']}")
    # 复用完整系统的真实输出，在相同药物上形成配对消融对照；不重复调用模型。
    for target, variant in (("mas_full_subset", "mas_no_reflection"),
                            ("mas_unseen_full", "mas_no_generalization")):
        ids = {p.stem for p in (RUNS / variant).glob("*.json") if not p.name.startswith("_")}
        selected = {d: r for d, r in test_groups.items() if d in ids}
        if selected:
            m = evaluate_run(ev, target, selected, source="mas")
            if m:
                allm[target] = m
    path.write_text(json.dumps(allm, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
