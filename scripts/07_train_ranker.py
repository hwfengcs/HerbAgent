"""步骤 7：在训练集上校准排序权重（系统的“学习”环节）。

阶段一（图谱特征）：对每个训练药物枚举全部候选通路，以“是否属于该药的文献佐证核心通路池”为标签，
用逻辑回归学习 13 维图谱拓扑 / 证据特征的权重（data/resources/ranker_weights_kg.json）。
在验证集药物上比较“人工先验权重”与“学习权重”的 Hit@8，择优保存。

阶段二（文献证据）：系统只会对排名前 ~40 的候选做文献核验，因此在每个训练药物的前 40 名候选上，
以 [图谱得分, 成分-靶点文献分, 靶点-疾病文献分] 拟合逻辑回归，换算为文献证据相对图谱得分的权重，
写入 data/resources/agent_weights.json（lit_it / lit_ty）。
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.agents.scoring import lit_score  # noqa: E402
from herbagent.config import DATASET_DIR, EXPERIMENTS_DIR, RESOURCES_DIR  # noqa: E402
from herbagent.dataset_utils import LitCache, drug_pool  # noqa: E402
from herbagent.kg.graph import DEFAULT_WEIGHTS, FEATURES, KGView, TCMKG, score_paths  # noqa: E402
from herbagent.tools.kg_tools import select_diverse  # noqa: E402

rng = random.Random(0)


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[float, np.ndarray]:
    """类别平衡 + L2 正则的逻辑回归（L-BFGS 求解），返回 (截距, 系数)。"""
    y = y.astype(float)
    w_pos, w_neg = len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max(len(y) - y.sum(), 1))
    sw = np.where(y > 0, w_pos, w_neg)
    Xb = np.hstack([np.ones((len(X), 1)), X])

    def loss(theta):
        z = Xb @ theta
        nll = np.sum(sw * (np.logaddexp(0, z) - y * z)) / len(y)
        reg = 0.5 * l2 * np.sum(theta[1:] ** 2) / len(y)
        p_ = 1 / (1 + np.exp(-z))
        grad = Xb.T @ (sw * (p_ - y)) / len(y)
        grad[1:] += l2 * theta[1:] / len(y)
        return nll + reg, grad

    res = minimize(loss, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:]


def drug_ids(name: str) -> list[str]:
    ids = []
    for line in (DATASET_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)["drug_id"]
        if d not in ids:
            ids.append(d)
    return ids


def gold_keys(name: str) -> dict:
    g = {}
    for line in (DATASET_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        g.setdefault(r["drug_id"], set()).add((r["mol_id"], r["target_id"], r["disease_id"]))
    return g


def hit_at8(view, drugs, gold, weights) -> float:
    hits, n = 0, 0
    for d in drugs:
        p = view.candidate_paths({d: 1.0})
        if p.empty:
            continue
        p = p.assign(kg_score=score_paths(p, weights)).sort_values("kg_score", ascending=False)
        top = {(m, int(t), int(y)) for m, t, y in zip(*[select_diverse(p, 8)[c] for c in ("mol_id", "target_id", "disease_id")])}
        for k in gold.get(d, ()):
            hits += k in top
            n += 1
    return hits / max(n, 1)


def main():
    kg = TCMKG()
    view = KGView(kg)
    lit = LitCache(kg)
    train, dev = drug_ids("train"), drug_ids("dev")
    dev_gold = gold_keys("dev")

    # ---------------- 阶段一：图谱特征 ----------------
    X, y, cache = [], [], {}
    for d in train:
        p = view.candidate_paths({d: 1.0})
        if p.empty:
            continue
        pool = drug_pool(view, lit, {d: 1.0})
        pos = {(m, int(t), int(dd)) for m, t, dd in zip(pool.mol_id, pool.target_id, pool.disease_id)} if not pool.empty else set()
        lab = np.array([(m, int(t), int(dd)) in pos for m, t, dd in zip(p.mol_id, p.target_id, p.disease_id)])
        idx = np.where(lab)[0].tolist() + rng.sample(np.where(~lab)[0].tolist(), min(1500, int((~lab).sum())))
        X.append(p.iloc[idx][FEATURES].to_numpy(dtype=float))
        y.append(lab[idx])
        cache[d] = (p, pos)
    X, y = np.vstack(X), np.concatenate(y)
    b0, coef = fit_logreg(X, y, l2=2.0)
    learned = {"bias": round(b0, 4), **{f: round(float(c), 4) for f, c in zip(FEATURES, coef)}}
    h_default = hit_at8(view, dev, dev_gold, DEFAULT_WEIGHTS)
    h_learned = hit_at8(view, dev, dev_gold, learned)
    best = learned if h_learned >= h_default else DEFAULT_WEIGHTS
    (RESOURCES_DIR / "ranker_weights_kg.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    print(f"[stage1] samples={len(y)} pos={int(y.sum())} dev Hit@8: default={h_default:.4f} learned={h_learned:.4f}")

    # ---------------- 阶段二：文献证据权重 ----------------
    X2, y2 = [], []
    for d, (p, pos) in cache.items():
        p = p.assign(kg_score=score_paths(p, best)).sort_values("kg_score", ascending=False).head(40)
        for r in p.itertuples():
            X2.append([r.kg_score, lit_score(lit.get_it(r.mol_id, int(r.target_id))[0]),
                       lit_score(lit.get_ty(int(r.target_id), int(r.disease_id))[0])])
            y2.append((r.mol_id, int(r.target_id), int(r.disease_id)) in pos)
    _, (c_kg, c_it, c_ty) = fit_logreg(np.array(X2), np.array(y2), l2=1.0)
    scale = max(c_kg, 1e-3)
    agent_w = {"lit_it": round(float(np.clip(c_it / scale, 0.0, 30.0)), 3),
               "lit_ty": round(float(np.clip(c_ty / scale, 0.0, 30.0)), 3)}
    path = RESOURCES_DIR / "agent_weights.json"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur.update(agent_w)
    path.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    print(f"[stage2] samples={len(y2)} pos={int(sum(y2))} coef(kg,it,ty)=({c_kg:.3f},{c_it:.3f},{c_ty:.3f}) -> {agent_w}")

    report = {"stage1": {"n_samples": int(len(y)), "n_pos": int(y.sum()), "learned_weights": learned,
                         "dev_hit@8_default": round(h_default, 4), "dev_hit@8_learned": round(h_learned, 4),
                         "selected": "learned" if best is learned else "default"},
              "stage2": {"n_samples": len(y2), "n_pos": int(sum(y2)),
                         "coef": {"kg_score": float(c_kg), "lit_it": float(c_it), "lit_ty": float(c_ty)},
                         "agent_weights": agent_w},
              "train_drugs": len(train), "dev_drugs": len(dev)}
    (EXPERIMENTS_DIR / "results").mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_DIR / "results" / "ranker_training.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
