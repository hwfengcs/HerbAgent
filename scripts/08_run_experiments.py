"""步骤 8：在测试集上运行各系统（多智能体 / ReAct / 纯 LLM / 纯图谱启发式 / 消融变体）。

每个测试药物运行一次（同一药物的多条参考通路共享一次输出），结果保存到
experiments/runs/<run_name>/<drug_id>.json，支持断点续跑。
“未见药物”(unseen) 设置下，系统使用遮蔽了该药物的知识图谱视图。

示例：
    python scripts/08_run_experiments.py --system mas --workers 6
    python scripts/08_run_experiments.py --system react --workers 6
    python scripts/08_run_experiments.py --system mas --run-name mas_no_lit --options "{\\"use_literature\\": false}" --subset 60
"""
import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import DATASET_DIR, EXPERIMENTS_DIR  # noqa: E402
from herbagent.dataset_utils import load_test_groups, subset_groups  # noqa: E402
from herbagent.kg.graph import KGView, get_kg  # noqa: E402


def make_system(name: str):
    if name == "mas":
        from herbagent.orchestrator import MultiAgentSystem
        return MultiAgentSystem()
    if name == "react":
        from herbagent.baselines.react_agent import ReActAgent
        return ReActAgent()
    if name == "llm_only":
        from herbagent.baselines.llm_only import LLMOnly
        return LLMOnly()
    if name == "kg":
        from herbagent.baselines.kg_heuristic import KGHeuristic
        return KGHeuristic()
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["mas", "react", "llm_only", "kg"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--options", default="{}", help="多智能体消融开关（JSON）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--subset", type=int, default=0, help="只跑分层子集中的 N 个药物")
    ap.add_argument("--keep-trace", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "dev"], help="dev 用于调参，test 用于最终评测")
    ap.add_argument("--setting", default="", help="只运行某一评测场景的药物：seen / unseen / formula")
    args = ap.parse_args()
    run_name = args.run_name or args.system
    if args.split == "dev" and not run_name.startswith("dev_"):
        run_name = "dev_" + run_name
    out_dir = EXPERIMENTS_DIR / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    options = json.loads(args.options)
    groups = load_test_groups(DATASET_DIR / f"{args.split}.jsonl")
    if args.setting:
        groups = type(groups)((d, r) for d, r in groups.items() if r[0]["setting"] == args.setting)
    if args.subset:
        groups = subset_groups(groups, args.subset)
    config_path = out_dir / "_config.json"
    config = {"system": args.system, "options": options, "subset": args.subset,
              "split": args.split, "setting": args.setting, "drug_ids": list(groups)}
    existing = {p.stem for p in out_dir.glob("*.json") if not p.name.startswith("_")}
    if existing:
        old = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        if (existing - set(groups) or any(old.get(k) != config[k] for k in ("system", "options", "subset"))
                or ("drug_ids" in old and old["drug_ids"] != config["drug_ids"])):
            raise ValueError("已有结果的配置或药物集合与本次不同，请使用新的 --run-name，避免混合不同实验。")
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    kg = get_kg()
    system = make_system(args.system)
    todo = [(d, recs) for d, recs in groups.items() if not (out_dir / f"{d}.json").exists()]
    print(f"[{run_name}] drugs={len(groups)} todo={len(todo)}", flush=True)
    lock, done, t0 = threading.Lock(), [0], time.time()

    def work(item):
        d, recs = item
        r0 = recs[0]
        view = KGView(kg, {d}) if r0["setting"] == "unseen" else KGView(kg)  # 验证集均为已收录药物
        try:
            if args.system == "mas":
                res = system.run(r0["question"], view=view, options=options)
            elif args.system == "react":
                res = system.run(r0["question"], view=view)
            elif args.system == "kg":
                res = system.run(r0["question"], view=view, drug=r0["drug"])
            else:
                res = system.run(r0["question"])
            if not args.keep_trace:
                res.pop("trace", None)
            res.update({"drug_id": d, "drug_name": r0["drug"], "setting": r0["setting"], "run_name": run_name})
            (out_dir / f"{d}.json").write_text(json.dumps(res, ensure_ascii=False, default=str), encoding="utf-8")
            status = "ok"
        except Exception as e:
            status = f"ERROR {type(e).__name__}: {e}"
            traceback.print_exc()
        with lock:
            done[0] += 1
            print(f"[{run_name}] {done[0]}/{len(todo)} {r0['drug']} ({r0['setting']}) {status} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(work, it) for it in todo]):
            f.result()


if __name__ == "__main__":
    main()
