// Discovery Lab: Zero-API-Key Reverse Disease Repurposing & Network Combination Synergy (s_AB)
import { esc, fmtInt, getJSON } from './core.js';
import { icon } from './icons.js';

export async function renderDiscovery() {
  const root = document.getElementById('disc-root');
  root.innerHTML = `<div class="ds-wrap">
    <div class="hero-eyebrow">COMPUTATIONAL DISCOVERY LAB · ZERO-API-KEY</div>
    <h2 class="page-h">反向药物重定位 &amp; 组合协同</h2>
    <p class="page-p">无需外部 LLM 密钥，基于全量内存知识图谱（504 药材 · 14,315 成分 · 94,951 关系）与超几何富集 / 网络邻近度算法（Menche-Cheng <i>s<sub>AB</sub></i>），毫秒级完成疾病靶点反推与配伍协同评估。</p>

    <div class="grid-2" style="align-items:start">
      <!-- 1. Reverse Disease Repurposing -->
      <div class="table-card" style="padding:20px">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
          <div>
            <b style="font-size:15px">1. 疾病反向药物重定位</b>
            <div class="muted" style="font-size:12px">Hypergeometric Target Enrichment (BH FDR) + Multi-Compound Convergence</div>
          </div>
          <span class="tag" style="white-space:nowrap">Reverse Screening</span>
        </div>
        <form id="rep-form" style="display:flex;gap:8px;margin-bottom:10px">
          <input id="rep-q" class="search" style="flex:1;min-width:0" value="糖尿病" placeholder="输入疾病中文或英文名，如 糖尿病 / Asthma" />
          <button class="primary-btn" type="submit">${icon('search')}筛选候选药物</button>
        </form>
        <div class="chips" id="rep-chips" style="justify-content:flex-start;margin:0 0 14px">
          <button type="button" data-d="糖尿病">糖尿病</button>
          <button type="button" data-d="哮喘">哮喘</button>
          <button type="button" data-d="阿尔茨海默病">阿尔茨海默病</button>
          <button type="button" data-d="高血压">高血压</button>
          <button type="button" data-d="类风湿关节炎">类风湿关节炎</button>
        </div>
        <div id="rep-out"><div class="muted">正在加载示例筛选结果…</div></div>
      </div>

      <!-- 2. Pairwise Network Combination Synergy -->
      <div class="table-card" style="padding:20px">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
          <div>
            <b style="font-size:15px">2. 配伍网络协同分析（<i>s<sub>AB</sub></i> 邻近度）</b>
            <div class="muted" style="font-size:12px">Network Separation Score s<sub>AB</sub> = ⟨d<sub>AB</sub>⟩ − (⟨d<sub>AA</sub>⟩ + ⟨d<sub>BB</sub>⟩)/2</div>
          </div>
          <span class="tag indigo">Combination Synergy</span>
        </div>
        <form id="syn-form" style="display:flex;gap:8px;margin-bottom:10px">
          <input id="syn-a" class="search" style="flex:1;min-width:0" value="人参" placeholder="药物 A（如 人参）" />
          <input id="syn-b" class="search" style="flex:1;min-width:0" value="丹参" placeholder="药物 B（如 丹参）" />
          <button class="primary-btn" type="submit">${icon('branch')}计算协同</button>
        </form>
        <div class="chips" id="syn-chips" style="justify-content:flex-start;margin:0 0 14px">
          <button type="button" data-a="人参" data-b="丹参">人参 + 丹参</button>
          <button type="button" data-a="黄芪" data-b="当归">黄芪 + 当归</button>
          <button type="button" data-a="麻黄" data-b="桂枝">麻黄 + 桂枝</button>
          <button type="button" data-a="黄连" data-b="黄芩">黄连 + 黄芩</button>
        </div>
        <div id="syn-out"><div class="muted">正在计算示例配伍协同…</div></div>
      </div>
    </div>
  </div>`;

  const runRep = async (disease) => {
    const out = document.getElementById('rep-out');
    out.innerHTML = '<div class="muted">正在全库筛选 504 味药材…</div>';
    try {
      const r = await getJSON(`/api/repurpose?disease=${encodeURIComponent(disease)}&top_k=8`);
      if (!r.found) {
        out.innerHTML = `<p class="muted">${esc(r.message)}</p>`;
        return;
      }
      out.innerHTML = `
        <div style="font-size:12.5px;color:var(--ink-3);margin-bottom:10px">
          目标疾病：<b>${esc(r.disease.name)}</b>（${esc(r.disease.en)} · ${esc(r.disease.system)}） · 疾病靶点 <b>${r.n_disease_targets}</b> 个 · 命中药材 <b>${r.n_matched_herbs}</b> / ${r.n_screened_herbs}
        </div>
        <table class="data-table">
          <thead><tr><th>#</th><th>候选药材</th><th class="num">靶点重合</th><th class="num">BH FDR</th><th class="num">评分</th><th>核心机制桥接</th></tr></thead>
          <tbody>${r.candidates.map((c, i) => `<tr>
            <td style="font-family:var(--mono)">${i + 1}</td>
            <td style="white-space:nowrap"><b>${esc(c.herb_name)}</b><div class="muted" style="font-size:11px">${esc(c.category)}</div></td>
            <td class="num" style="white-space:nowrap">${c.overlap_targets}/${c.disease_targets}</td>
            <td class="num" style="font-family:var(--mono);font-size:11.5px;white-space:nowrap">${c.padj.toExponential(1)}</td>
            <td class="num win">${(c.repurposing_score * 100).toFixed(1)}</td>
            <td style="font-size:11.5px">${c.bridges.slice(0, 2).map((b) => `<span class="ev-chip">${esc(b.ingredient)} → <b>${esc(b.target)}</b></span>`).join(' ')}</td>
          </tr>`).join('')}</tbody>
        </table>`;
    } catch (e) {
      out.innerHTML = '<p class="muted">重定位筛选请求失败，请重试。</p>';
    }
  };

  const runSyn = async (a, b) => {
    const out = document.getElementById('syn-out');
    out.innerHTML = '<div class="muted">正在 PPI 网络计算最短路径邻近度…</div>';
    try {
      const r = await getJSON(`/api/synergy?drug_a=${encodeURIComponent(a)}&drug_b=${encodeURIComponent(b)}`);
      if (!r.found) {
        out.innerHTML = `<p class="muted">${esc(r.message)}</p>`;
        return;
      }
      const m = r.metrics;
      const badgeCls = r.regime === 'complementary_synergy' ? '' : r.regime === 'overlapping_potentiation' ? 'indigo' : 'red';
      out.innerHTML = `
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px">
          <span class="tag ${badgeCls}">${esc(r.regime_label)}</span>
          <span class="muted" style="font-size:12px">${esc(r.drug_a.name)}（${fmtInt(r.drug_a.n_targets)} 靶点） + ${esc(r.drug_b.name)}（${fmtInt(r.drug_b.n_targets)} 靶点）</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px">
          <div class="kpi" style="padding:12px"><div class="v" style="font-size:26px">${m.separation_s_ab ?? '—'}</div><div class="l">分离度 s<sub>AB</sub></div></div>
          <div class="kpi" style="padding:12px"><div class="v" style="font-size:26px">${(m.target_jaccard * 100).toFixed(1)}%</div><div class="l">靶点 Jaccard</div></div>
          <div class="kpi" style="padding:12px"><div class="v" style="font-size:26px">${fmtInt(m.shared_targets)}</div><div class="l">共享靶点</div></div>
          <div class="kpi" style="padding:12px"><div class="v" style="font-size:26px">${fmtInt(m.shared_diseases)}</div><div class="l">汇聚疾病</div></div>
        </div>
        ${r.shared_target_symbols.length ? `<div style="margin-bottom:12px;font-size:12px"><b>核心共享靶点：</b>${r.shared_target_symbols.slice(0, 10).map((t) => `<span class="ent target" style="margin:2px 3px">${esc(t)}</span>`).join('')}</div>` : ''}
        <table class="data-table">
          <thead><tr><th>汇聚疾病</th><th>疾病系统</th><th class="num">${esc(r.drug_a.name)} 靶点</th><th class="num">${esc(r.drug_b.name)} 靶点</th><th class="num">联合覆盖</th></tr></thead>
          <tbody>${r.top_synergistic_diseases.slice(0, 6).map((d) => `<tr>
            <td><b>${esc(d.disease)}</b></td>
            <td class="muted" style="font-size:11.5px">${esc(d.system)}</td>
            <td class="num">${d.targets_a}</td>
            <td class="num">${d.targets_b}</td>
            <td class="num win">${d.complementary_targets}</td>
          </tr>`).join('')}</tbody>
        </table>`;
    } catch (e) {
      out.innerHTML = '<p class="muted">协同计算失败，请重试。</p>';
    }
  };

  document.getElementById('rep-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = document.getElementById('rep-q').value.trim();
    if (q) runRep(q);
  });
  document.getElementById('rep-chips').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-d]');
    if (!b) return;
    document.getElementById('rep-q').value = b.dataset.d;
    runRep(b.dataset.d);
  });

  document.getElementById('syn-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const a = document.getElementById('syn-a').value.trim();
    const b = document.getElementById('syn-b').value.trim();
    if (a && b) runSyn(a, b);
  });
  document.getElementById('syn-chips').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-a]');
    if (!b) return;
    document.getElementById('syn-a').value = b.dataset.a;
    document.getElementById('syn-b').value = b.dataset.b;
    runSyn(b.dataset.a, b.dataset.b);
  });

  await Promise.all([runRep('糖尿病'), runSyn('人参', '丹参')]);
}
