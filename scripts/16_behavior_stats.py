"""步骤 16：系统行为统计（工具调用分布、ReAct 步数、审稿/演化统计），输出 experiments/results/behavior.json。"""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import EXPERIMENTS_DIR  # noqa: E402
from herbagent.tools import TOOLS  # noqa: E402

RUNS = EXPERIMENTS_DIR / "runs"


def load(run):
    return [json.loads(p.read_text(encoding="utf-8")) for p in (RUNS / run).glob("*.json") if not p.name.startswith("_")]


def tool_profile(rs):
    cat = Counter()
    per_tool = Counter()
    for r in rs:
        for t, n in (r.get("tool_stats") or {}).items():
            per_tool[t] += n
            cat[TOOLS[t].category if t in TOOLS else "other"] += n
    n = max(len(rs), 1)
    return {"tool_calls_per_drug": round(sum(per_tool.values()) / n, 1),
            "by_category_per_drug": {k: round(v / n, 1) for k, v in cat.items()},
            "top_tools_per_drug": {k: round(v / n, 2) for k, v in per_tool.most_common(8)}}


def main():
    out = {}
    mas = load("mas")
    if mas:
        verdicts, n_rounds, changes = Counter(), [], Counter()
        for r in mas:
            n_rounds.append(len(r.get("reviews") or []))
            for rv in r.get("reviews") or []:
                verdicts.update(rv.get("counts") or {})
            changes.update(c["type"] for c in r.get("evolution_log") or [])
        n = len(mas)
        origins = Counter(p.get("origin") for r in mas for p in r["answer"]["paths"])
        out["mas"] = {**tool_profile(mas), "n": n, "avg_review_rounds": round(mean(n_rounds), 2),
                      "verdicts_per_drug": {k: round(v / n, 2) for k, v in verdicts.items()},
                      "evolution_changes_per_drug": {k: round(v / n, 2) for k, v in changes.items()},
                      "final_path_origin": dict(origins),
                      "llm_calls": round(mean(r["usage"]["calls"] for r in mas), 2),
                      "reasoning_token_share": round(sum(r["usage"]["reasoning_tokens"] for r in mas) /
                                                     max(sum(r["usage"]["completion_tokens"] for r in mas), 1), 3),
                      "confidence": dict(Counter(r["answer"].get("confidence") for r in mas))}
    react = load("react")
    if react:
        out["react"] = {**tool_profile(react), "n": len(react), "avg_steps": round(mean(r.get("steps", 0) for r in react), 2),
                        "steps_hist": dict(sorted(Counter(r.get("steps", 0) for r in react).items())),
                        "used_literature": round(mean(any(TOOLS[t].category == "literature" for t in (r.get("tool_stats") or {}) if t in TOOLS) for r in react), 3),
                        "used_bio": round(mean(any(TOOLS[t].category == "bio" for t in (r.get("tool_stats") or {}) if t in TOOLS) for r in react), 3),
                        "used_find_paths": round(mean("find_mechanism_paths" in (r.get("tool_stats") or {}) for r in react), 3),
                        "empty_answers": sum(1 for r in react if not r["answer"]["paths"]),
                        "llm_calls": round(mean(r["usage"]["calls"] for r in react), 2)}
    llm = load("llm_only")
    if llm:
        out["llm_only"] = {"n": len(llm), "empty_answers": sum(1 for r in llm if not r["answer"]["paths"])}
    (EXPERIMENTS_DIR / "results" / "behavior.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
