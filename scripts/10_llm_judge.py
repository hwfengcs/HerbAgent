"""步骤 10：LLM 评审（LLM-as-a-Judge）——解释质量盲评 + 多智能体 vs ReAct 成对比较。

- 评审模型：JUDGE_MODEL（默认 deepseek-v4-pro，强于被测系统所用的 deepseek-flash）；
- 盲评：隐去系统名称，只给出“回答 + 每条通路在知识图谱中的逐跳核验结果”；
- 维度（1-5 分）：证据忠实度、机制合理性、完整性、表达清晰度；
- 成对比较：同一药物的两份回答交换顺序各评一次，两次结论一致才计胜负，否则记平局（消除位置偏差）。

    python scripts/10_llm_judge.py --subset 60
输出：experiments/results/judge.json
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import CACHE_DIR, EXPERIMENTS_DIR, JUDGE_MODEL  # noqa: E402
from herbagent.dataset_utils import load_test_groups, subset_groups  # noqa: E402
from herbagent.evaluation import Evaluator  # noqa: E402
from herbagent.kg.graph import get_kg  # noqa: E402
from herbagent.llm import LLMClient, Usage  # noqa: E402

SYSTEMS = ["mas", "react", "llm_only", "kg"]
DIMS = ["faithfulness", "plausibility", "completeness", "clarity"]

SCORE_PROMPT = """你是中药网络药理学领域的资深审稿专家。下面是某个系统针对用户问题给出的“药物-活性成分-靶点-疾病”作用机制回答，
以及评测方对每条通路在 TCMSP 知识图谱中的逐跳核验结果（✓ 表示该跳在图谱中存在，✗ 表示不存在或无法核验）。
请从以下四个维度分别打 1-5 分（5 最好），并给出一句话理由：
- faithfulness 证据忠实度：解释是否基于可核验的证据、是否存在编造或无法核验的断言（结合逐跳核验结果）；
- plausibility 机制合理性：成分-靶点-疾病链条在生物学上是否合理，是否符合该药物已知药理与传统功效；
- completeness 完整性：是否覆盖多成分、多靶点、多通路，是否对每一跳给出解释并有整体概述；
- clarity 表达清晰度：结构是否清晰、术语是否准确、是否便于理解。
只输出 JSON：{"faithfulness": 1-5, "plausibility": 1-5, "completeness": 1-5, "clarity": 1-5, "reason": "一句话"}"""

PAIR_PROMPT = """你是中药网络药理学领域的资深审稿专家。下面是两个系统针对同一问题给出的作用机制回答（A 与 B），
附有每条通路在 TCMSP 知识图谱中的逐跳核验结果（✓/✗）。请综合证据可靠性、机制合理性、完整性与清晰度，判断哪个回答更好。
只输出 JSON：{"winner": "A" | "B" | "tie", "reason": "一句话"}"""


def render(ev: Evaluator, records: list, result: dict) -> str:
    a = result.get("answer") or {}
    herbs = ev.drug_herbs(records[0])
    lines = [f"整体概述：{(a.get('summary') or '（无）')[:600]}"]
    for i, p in enumerate((a.get("paths") or [])[:8], 1):
        nm = lambda x: x.get("symbol") or x.get("name") if isinstance(x, dict) else x  # noqa: E731
        ii, _ = ev._resolve("ingredient", p.get("ingredient"))
        ti, _ = ev._resolve("target", p.get("target"))
        di, _ = ev._resolve("disease", p.get("disease"))
        v = ev.path_validity(herbs, ii, ti, di)
        mark = "".join("✓" if v[k] else "✗" for k in ("drug_ingredient", "ingredient_target", "target_disease"))
        lines.append(f"{i}. {records[0]['drug']} → {nm(p.get('ingredient'))} → {nm(p.get('target'))} → {nm(p.get('disease'))}"
                     f"  [图谱核验 药-成分/成分-靶点/靶点-疾病: {mark}]\n   解释：{str(p.get('explanation') or '')[:300]}")
    if len(lines) == 1:
        lines.append("（未给出任何通路）")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    kg = get_kg()
    ev = Evaluator(kg)
    groups = subset_groups(load_test_groups(), args.subset, seed=11)
    runs = EXPERIMENTS_DIR / "runs"
    llm = LLMClient(model=JUDGE_MODEL, cache_path=CACHE_DIR / "llm_judge_cache.sqlite")
    usage = Usage()

    def load(sysname, d):
        f = runs / sysname / f"{d}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    jobs = []
    for d, recs in groups.items():
        for s in SYSTEMS:
            r = load(s, d)
            if r is not None:
                jobs.append((d, s, recs, r))

    def score(job):
        d, s, recs, r = job
        user = f"问题：{recs[0]['question']}\n\n回答：\n{render(ev, recs, r)}"
        try:
            out = llm.chat_json([{"role": "system", "content": SCORE_PROMPT}, {"role": "user", "content": user}],
                                mode="fast", usage=usage, max_tokens=800)
        except Exception:  # 评审失败的样本跳过
            return None
        try:
            return {"drug_id": d, "drug": recs[0]["drug"], "system": s,
                    **{k: float(out.get(k, 0)) for k in DIMS}, "reason": out.get("reason", "")}
        except (TypeError, ValueError):
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scored = [x for x in ex.map(score, jobs) if x and all(1 <= x[k] <= 5 for k in DIMS)]

    pairs = []
    for d, recs in groups.items():
        a, b = load("mas", d), load("react", d)
        if a and b:
            pairs.append((recs, render(ev, recs, a), render(ev, recs, b)))

    def judge_pair(item):
        recs, ma, rb = item
        verdicts = []
        for first, second, mapping in ((ma, rb, {"A": "mas", "B": "react"}), (rb, ma, {"A": "react", "B": "mas"})):
            user = f"问题：{recs[0]['question']}\n\n【回答 A】\n{first}\n\n【回答 B】\n{second}"
            try:
                out = llm.chat_json([{"role": "system", "content": PAIR_PROMPT}, {"role": "user", "content": user}],
                                    mode="fast", usage=usage, max_tokens=500)
                winner = out.get("winner")
                if winner not in ("A", "B", "tie"):
                    return None
                verdicts.append(mapping.get(winner, "tie"))
            except Exception:
                return None
        return verdicts[0] if verdicts[0] == verdicts[1] else "tie"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        outcomes = list(ex.map(judge_pair, pairs))
    valid_outcomes = [v for v in outcomes if v is not None]

    scores = {s: {k: round(mean(x[k] for x in scored if x["system"] == s), 3) for k in DIMS}
              for s in SYSTEMS if any(x["system"] == s for x in scored)}
    for s in scores:
        scores[s]["overall"] = round(mean(scores[s][k] for k in DIMS), 3)
    out = {"judge_model": JUDGE_MODEL, "n_drugs": len(groups), "scores": scores,
           "scoring_coverage": {s: {"requested": sum(j[1] == s for j in jobs),
                                      "scored": sum(x["system"] == s for x in scored)} for s in SYSTEMS},
           "pairwise": {"mas_win": valid_outcomes.count("mas"), "react_win": valid_outcomes.count("react"),
                        "tie": valid_outcomes.count("tie"), "n": len(valid_outcomes),
                        "failed": len(outcomes) - len(valid_outcomes)},
           "usage": {k: v for k, v in usage.to_dict().items() if k != "cost_usd"}, "details": scored}
    (EXPERIMENTS_DIR / "results").mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_DIR / "results" / "judge.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("scores", "pairwise", "usage")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
