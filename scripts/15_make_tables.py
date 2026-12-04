"""步骤 15：由评测结果自动生成实验报告表格（experiments/results/tables.md）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import EXPERIMENTS_DIR  # noqa: E402

RES = EXPERIMENTS_DIR / "results"
NAMES = {"mas": "多智能体（本系统）", "react": "ReAct 单智能体", "llm_only": "纯 LLM（无工具）", "kg": "图谱启发式（无 LLM）",
         "mas_full_subset": "完整系统（子集）", "mas_no_reflection": "− 反思/演化闭环", "mas_no_literature": "− 文献核验",
         "mas_no_prior": "− LLM 知识先验", "mas_no_bio": "− 生物学验证（富集/PPI）", "mas_no_tournament": "− 锦标赛重排",
         "mas_fast": "全程快思考", "mas_unseen_full": "完整系统（未收录药物）", "mas_no_generalization": "− 泛化推断（未收录药物）",
         "dev_kg": "图谱启发式", "dev_mas_default": "多智能体·默认多样性", "dev_mas_prior4": "多智能体·知识先验×4",
         "dev_mas_div": "多智能体·强多样性（最终）", "dev_mas_div_prior2": "多智能体·强多样性+先验×2"}
COLS = [("q_ref_precision@8", "参考集精确率"), ("path_hit@8", "Path-Hit@8"), ("mrr@8", "MRR@8"), ("ingredient_hit@8", "成分命中"),
        ("target_hit@8", "靶点命中"), ("disease_hit@8", "疾病命中"), ("it_hit@8", "成分-靶点"), ("td_hit@8", "靶点-疾病"),
        ("q_validity@8", "图谱可验证率")]


def pct(v):
    return "–" if v is None else f"{v * 100:.1f}%"


def table(M, runs, part="overall", eff=True):
    head = "| 系统 | " + " | ".join(c[1] for c in COLS) + (" | 耗时/药物 | LLM 调用 | tokens | 费用/药物* |" if eff else " |")
    sep = "|---" * (len(COLS) + 1 + (4 if eff else 0)) + "|"
    rows = [head, sep]
    for r in runs:
        if r not in M or part not in M[r]:
            continue
        o = M[r][part]
        best = {k: max((M[x][part].get(k) or 0) for x in runs if x in M and part in M[x]) for k, _ in COLS}
        cells = []
        for k, _ in COLS:
            v = o.get(k)
            s = f"{v:.4f}" if k == "mrr@8" and v is not None else pct(v)
            cells.append(f"**{s}**" if v is not None and v == best[k] and len(runs) > 1 else s)
        line = f"| {NAMES.get(r, r)} | " + " | ".join(cells)
        if eff:
            tok = (o.get("q_prompt_tokens") or 0) + (o.get("q_completion_tokens") or 0)
            line += (f" | {o.get('q_latency_s', 0):.1f}s | {o.get('q_llm_calls', 0):.1f} | {tok / 1000:.1f}k | "
                     f"${M[r]['cost_total_usd'] / M[r]['n_drugs']:.4f} |")
        else:
            line += " |"
        rows.append(line)
    return "\n".join(rows)


def main():
    M = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
    out = ["# 实验结果表（自动生成）", "", "## 主实验（测试集 500 条 / 220 个药物）", "", table(M, ["mas", "react", "kg", "llm_only"]),
           "", "\\* 费用使用代码内固定的 deepseek-flash 单价估算，不代表供应商实际账单；耗时受并发和外部 API 缓存影响。", ""]
    for part, title in (("seen", "已收录药物"), ("unseen", "未收录药物（遮蔽评测）"), ("formula", "中成药方剂")):
        out += [f"### 分场景：{title}", "", table(M, ["mas", "react", "kg", "llm_only"], part, eff=False), ""]
    abl = ["mas_full_subset", "mas_no_reflection", "mas_no_literature", "mas_no_prior", "mas_no_bio", "mas_no_tournament", "mas_fast"]
    if any(a in M for a in abl):
        n = M.get("mas_full_subset", M[next(a for a in abl if a in M)])["n_drugs"]
        out += [f"## 消融实验（{n} 个药物的相同分层子集）", "", table(M, [a for a in abl if a in M]), ""]
    gen = ["mas_unseen_full", "mas_no_generalization"]
    if all(g in M for g in gen):
        out += [f"## 泛化推断消融（{M[gen[0]]['n_drugs']} 个遮蔽药物）", "", table(M, gen), ""]
    dev = ["dev_kg", "dev_mas_default", "dev_mas_prior4", "dev_mas_div", "dev_mas_div_prior2"]
    if any(d in M for d in dev):
        out += ["## 验证集调参（23 个药物 / 84 条）", "", table(M, [d for d in dev if d in M]), ""]
    jp = RES / "judge.json"
    if jp.exists():
        J = json.loads(jp.read_text(encoding="utf-8"))
        out += [f"## LLM 评审（{J['judge_model']}，{J['n_drugs']} 个药物，1–5 分）", "",
                "| 系统 | 证据忠实度 | 机制合理性 | 完整性 | 表达清晰度 | 平均 |", "|---|---|---|---|---|---|"]
        for s, sc in J["scores"].items():
            out.append(f"| {NAMES.get(s, s)} | {sc['faithfulness']:.2f} | {sc['plausibility']:.2f} | {sc['completeness']:.2f} | "
                       f"{sc['clarity']:.2f} | **{sc['overall']:.2f}** |")
        p = J["pairwise"]
        out += ["", f"成对比较（多智能体 vs ReAct，交换顺序两次一致才计胜负）：多智能体胜 {p['mas_win']}、ReAct 胜 {p['react_win']}、"
                    f"平局 {p['tie']}（共 {p['n']} 个药物）", ""]
    (RES / "tables.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
