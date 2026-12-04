// Benchmark & evaluation dashboard: Multi-Agent vs ReAct vs KG-Heuristic vs Pure LLM
import { fmtInt, getJSON, pct } from './core.js';
import { icon } from './icons.js';

const charts = [];

export async function renderEvaluation() {
  const root = document.getElementById('eval-root');
  let data;
  try {
    data = await getJSON('/api/eval');
  } catch (e) {
    root.innerHTML = `<div class="empty">${icon('chart')}<p>暂时无法加载评测数据，请先运行评测脚本或刷新重试。</p></div>`;
    return;
  }
  const m = data.metrics || {};
  const judge = data.judge || {};
  const mas = m.mas?.overall;
  if (!mas) {
    root.innerHTML = `<div class="empty">${icon('chart')}<p>尚未找到主实验评测结果（experiments/results/metrics.json）。</p></div>`;
    return;
  }

  const systems = [
    ['mas', 'HerbAgent（多智能体）', true],
    ['react', 'ReAct 单智能体', false],
    ['kg', '图谱启发式（无 LLM）', false],
    ['llm_only', '纯 LLM（无工具）', false],
  ].filter(([k]) => m[k]?.overall);

  const cols = [
    ['q_ref_precision@8', '参考集精确率', pct, true],
    ['path_hit@8', 'Path-Hit@8', pct, true],
    ['mrr@8', 'MRR@8', (v) => (v ?? 0).toFixed(4), true],
    ['ingredient_hit@8', '成分命中', pct, true],
    ['target_hit@8', '靶点命中', pct, true],
    ['disease_hit@8', '疾病命中', pct, true],
    ['q_validity@8', '图谱可验证率', pct, true],
    ['q_latency_s', '耗时 / 药', (v) => `${(v ?? 0).toFixed(1)}s`, false],
    ['q_llm_calls', 'LLM 调用', (v) => (v ?? 0).toFixed(1), false],
    ['q_cost_usd', '估算费用', (v) => `$${(v ?? 0).toFixed(4)}`, false],
  ];

  const best = {};
  cols.forEach(([k, , , hi]) => {
    if (!hi) return;
    best[k] = Math.max(...systems.map(([s]) => m[s].overall[k] ?? -1));
  });

  const ablations = [
    ['mas_full_subset', '完整系统（同批 61 药）'],
    ['mas_fast', '全程快思考'],
    ['mas_no_tournament', '关闭锦标赛重排'],
    ['mas_no_prior', '关闭知识先验'],
    ['mas_no_bio', '关闭富集 / PPI'],
    ['mas_no_literature', '关闭文献核验'],
    ['mas_no_reflection', '关闭反思 / 演化'],
  ].filter(([k]) => m[k]?.overall);

  root.innerHTML = `<div class="eval-wrap">
    <div class="hero-eyebrow">OPEN BENCHMARK SUITE</div>
    <h2 class="page-h">系统评测与对比基准</h2>
    <p class="page-p">基于 ${fmtInt(mas.n)} 条四跳参考通路、${fmtInt(mas.q_n)} 个药物（覆盖已收录、遮蔽泛化与中成药方剂）的标准化测试集，对比多智能体、ReAct、图谱启发式与纯 LLM 四个系统（每药输出 Top-8 通路）。</p>

    <div class="kpis">
      ${[
        [pct(mas['q_ref_precision@8'], 1), '参考集精确率', 'Top-8 输出属于文献佐证参考池'],
        [pct(mas['ingredient_hit@8'], 1), '活性成分命中率', 'Ingredient-Hit@8'],
        [pct(mas['target_hit@8'], 1), '作用靶点命中率', 'Target-Hit@8'],
        [pct(mas['q_validity@8'], 1), '图谱可验证率', '三跳关系在完整图谱成立'],
        [`$${mas.q_cost_usd.toFixed(4)}`, '单药平均成本', `均耗时 ${mas.q_latency_s.toFixed(1)}s · ${mas.q_llm_calls.toFixed(1)} 次调用`],
      ].map(([v, l, sub], i) => `<div class="kpi" style="animation-delay:${i * 0.05}s">
        <div class="v">${v}</div><div class="l">${l}</div><div class="muted" style="font-size:11.5px;margin-top:4px">${sub}</div>
      </div>`).join('')}
    </div>

    <div class="table-card">
      <div class="th">主实验：四系统端到端对比 <span class="muted">绿色高亮为最优</span></div>
      <div style="overflow:auto"><table class="data-table">
        <thead><tr><th>系统</th>${cols.map(([, label]) => `<th class="num">${label}</th>`).join('')}</tr></thead>
        <tbody>${systems.map(([k, label, bold]) => `<tr>
          <td>${bold ? `<b>${label}</b>` : label}</td>
          ${cols.map(([ck, , fmt, hi]) => {
            const val = m[k].overall[ck];
            const isWin = hi && val != null && Math.abs(val - best[ck]) < 1e-6;
            return `<td class="num ${isWin ? 'win' : ''}">${val == null ? '—' : fmt(val)}</td>`;
          }).join('')}
        </tr>`).join('')}</tbody>
      </table></div>
    </div>

    <div class="grid-2">
      <div class="chart-card"><div class="chart-head"><b>分场景参考集精确率</b><span class="muted">已收录 / 遮蔽泛化 / 中成药方剂</span></div><div id="ev-scenario" class="chart"></div></div>
      <div class="chart-card"><div class="chart-head"><b>逐跳实体与关系命中率</b><span class="muted">Top-8 覆盖情况</span></div><div id="ev-hops" class="chart"></div></div>
    </div>

    <div class="grid-2">
      <div class="chart-card"><div class="chart-head"><b>模块消融实验（61 药同批子集）</b><span class="muted">参考集精确率变化</span></div><div id="ev-ablation" class="chart"></div></div>
      <div class="chart-card"><div class="chart-head"><b>解释质量盲评（LLM-as-a-Judge）</b><span class="muted">${judge.n_drugs || 60} 药 · 4 维度（满分 5 分）</span></div><div id="ev-judge" class="chart"></div></div>
    </div>

    <p class="eval-caption">注：参考集由知识图谱拓扑、类药性与 PubMed 摘要共现构建，属弱监督机制参考，不等同于临床疗效金标准。解释盲评中 ReAct 在叙述流畅度上得分更高（4.30 vs 3.94），而 HerbAgent 在参考集精确率上高出 22.17 个百分点（71.56% vs 49.39%）。</p>
  </div>`;

  const palette = { mas: '#0f766e', react: '#4338ca', kg: '#94a3b8', llm_only: '#d97706' };

  // 1. Per-scenario Ref-Precision@8
  const c1 = echarts.init(document.getElementById('ev-scenario'), null, { renderer: 'svg' });
  charts.push(c1);
  c1.setOption({
    tooltip: { trigger: 'axis', valueFormatter: (v) => `${v}%` },
    legend: { bottom: 0, textStyle: { color: '#6e6e73', fontSize: 11 } },
    grid: { left: 46, right: 16, top: 18, bottom: 38 },
    xAxis: { type: 'category', data: ['已收录药物 (179)', '遮蔽泛化 (39)', '中成药方剂 (2)'], axisLine: { lineStyle: { color: '#e5e5ea' } }, axisLabel: { color: '#3a3a3c', fontSize: 11.5 } },
    yAxis: { type: 'value', max: 100, axisLabel: { formatter: '{value}%', color: '#8e8e93' }, splitLine: { lineStyle: { color: '#f0f0f2' } } },
    series: systems.map(([k, name]) => ({
      name,
      type: 'bar',
      barMaxWidth: 22,
      itemStyle: { color: palette[k], borderRadius: [5, 5, 0, 0] },
      data: ['seen', 'unseen', 'formula'].map((sc) => +(((m[k]?.[sc]?.['q_ref_precision@8']) ?? 0) * 100).toFixed(1)),
    })),
  });

  // 2. Per-hop hit rates
  const c2 = echarts.init(document.getElementById('ev-hops'), null, { renderer: 'svg' });
  charts.push(c2);
  const hopKeys = [['ingredient_hit@8', '成分'], ['target_hit@8', '靶点'], ['disease_hit@8', '疾病'], ['it_hit@8', '成分-靶点'], ['td_hit@8', '靶点-疾病']];
  c2.setOption({
    tooltip: { trigger: 'axis', valueFormatter: (v) => `${v}%` },
    legend: { bottom: 0, textStyle: { color: '#6e6e73', fontSize: 11 } },
    grid: { left: 46, right: 16, top: 18, bottom: 38 },
    xAxis: { type: 'category', data: hopKeys.map((x) => x[1]), axisLine: { lineStyle: { color: '#e5e5ea' } }, axisLabel: { color: '#3a3a3c', fontSize: 11.5 } },
    yAxis: { type: 'value', max: 60, axisLabel: { formatter: '{value}%', color: '#8e8e93' }, splitLine: { lineStyle: { color: '#f0f0f2' } } },
    series: systems.map(([k, name]) => ({
      name,
      type: 'bar',
      barMaxWidth: 16,
      itemStyle: { color: palette[k], borderRadius: [4, 4, 0, 0] },
      data: hopKeys.map(([hk]) => +(((m[k]?.overall?.[hk]) ?? 0) * 100).toFixed(1)),
    })),
  });

  // 3. Ablation Study
  if (ablations.length) {
    const c3 = echarts.init(document.getElementById('ev-ablation'), null, { renderer: 'svg' });
    charts.push(c3);
    const rev = [...ablations].reverse();
    c3.setOption({
      tooltip: { trigger: 'axis', valueFormatter: (v) => `${v}%` },
      grid: { left: 130, right: 44, top: 10, bottom: 24 },
      xAxis: { type: 'value', min: 45, max: 80, axisLabel: { formatter: '{value}%', color: '#8e8e93' }, splitLine: { lineStyle: { color: '#f0f0f2' } } },
      yAxis: { type: 'category', data: rev.map(([, l]) => l), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#3a3a3c', fontSize: 11.5 } },
      series: [{
        type: 'bar',
        barWidth: 14,
        data: rev.map(([k]) => ({
          value: +(((m[k]?.overall?.['q_ref_precision@8']) ?? 0) * 100).toFixed(2),
          itemStyle: { color: k === 'mas_full_subset' ? '#0f766e' : k.includes('reflection') || k.includes('literature') ? '#c2412d' : '#64748b', borderRadius: [0, 5, 5, 0] },
        })),
        label: { show: true, position: 'right', formatter: '{c}%', color: '#6e6e73', fontSize: 11 },
      }],
    });
  }

  // 4. LLM-as-a-Judge
  if (judge.scores) {
    const c4 = echarts.init(document.getElementById('ev-judge'), null, { renderer: 'svg' });
    charts.push(c4);
    const dims = [['faithfulness', '证据忠实度'], ['plausibility', '机制合理性'], ['completeness', '完整性'], ['clarity', '表达清晰度']];
    c4.setOption({
      tooltip: { trigger: 'axis' },
      legend: { bottom: 0, textStyle: { color: '#6e6e73', fontSize: 11 } },
      grid: { left: 40, right: 16, top: 18, bottom: 38 },
      xAxis: { type: 'category', data: dims.map((d) => d[1]), axisLine: { lineStyle: { color: '#e5e5ea' } }, axisLabel: { color: '#3a3a3c', fontSize: 11.5 } },
      yAxis: { type: 'value', min: 0, max: 5, axisLabel: { color: '#8e8e93' }, splitLine: { lineStyle: { color: '#f0f0f2' } } },
      series: systems.filter(([k]) => judge.scores[k]).map(([k, name]) => ({
        name,
        type: 'bar',
        barMaxWidth: 18,
        itemStyle: { color: palette[k], borderRadius: [4, 4, 0, 0] },
        data: dims.map(([dk]) => +(judge.scores[k][dk] ?? 0).toFixed(2)),
      })),
    });
  }

  window.addEventListener('resize', () => charts.forEach((c) => c.resize()));
}
