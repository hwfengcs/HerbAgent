"""步骤 11：录制演示案例（真实运行多智能体系统，保存完整结果与事件轨迹，供前端离线回放）。

    python scripts/11_record_demos.py            # 录制全部
    python scripts/11_record_demos.py renshen    # 只录制指定案例
输出：data/demos/<id>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import ROOT  # noqa: E402
from herbagent.orchestrator import MultiAgentSystem  # noqa: E402

DEMOS = [
    ("huoxiang", "藿香正气丸的作用机制是什么？", "藿香正气丸", "未收录方剂 · 泛化推断", {}),
    ("qishen", "芪参益气滴丸治疗疾病的分子机制是怎样的？", "芪参益气滴丸", "中成药滴丸 · 君臣佐使", {}),
    ("renshen", "人参的作用机制是什么？", "人参", "补虚药 · 大补元气", {}),
    ("danggui", "请解析当归可能通过哪些活性成分作用于哪些靶点，进而影响哪些疾病。", "当归", "补虚药 · 补血活血", {}),
    ("danshen", "丹参发挥药效的物质基础和作用靶点是什么？", "丹参", "活血化瘀药", {}),
    ("wuweizi", "五味子的作用机制是什么？", "五味子", "别名链接 → 北五味子", {}),
    ("tianma", "天麻治疗疾病的作用通路是什么？", "天麻", "未收录药材 · 成分推断", {}),
    ("quercetin", "槲皮素可能通过哪些靶点影响哪些疾病？", "槲皮素", "单体成分输入", {}),
]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    out = ROOT / "data" / "demos"
    out.mkdir(parents=True, exist_ok=True)
    mas = MultiAgentSystem()
    for did, q, title, sub, opts in DEMOS:
        if only and did not in only:
            continue
        r = mas.run(q, options=opts)
        r.update({"demo_title": title, "demo_subtitle": sub, "engine": "mas"})
        (out / f"{did}.json").write_text(json.dumps(r, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{did}: {len(r['answer']['paths'])} paths, {r['latency_s']}s, ${r['usage']['cost_usd']:.4f}", flush=True)
