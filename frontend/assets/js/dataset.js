// 测试数据集页：统计分布 + 可筛选浏览
import { esc, fmtInt, getJSON } from './core.js';
import { icon } from './icons.js';

const SET_CN = { seen: '已收录药物', unseen: '未收录药物（遮蔽）', formula: '中成药方剂' };
const charts = [];
let state = { setting: '', category: '', q: '', page: 1 };

export async function renderDataset() {
  const root = document.getElementById('ds-root');
  const st = await getJSON('/api/dataset/stats').catch(() => ({}));
  if (!st.n_records) { root.innerHTML = `<div class="empty">${icon('table')}<p>测试集尚未构建。请执行 scripts/06_build_dataset.py。</p></div>`; return; }
  root.innerHTML = `<div class="ds-wrap">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:20px">
      <div><h2 class="page-h">测试数据集</h2>
      <p class="page-p">“药物-活性成分-靶点-疾病”四跳问答测试集：来自 TCMSP 知识图谱的真实通路，经文献共现佐证与网络核心性筛选，按药物功效类别分层抽样。</p></div>
      <div class="dl"><a class="ghost-btn" href="/download/test.xlsx">${icon('table')}下载 xlsx</a><a class="ghost-btn" href="/download/test.jsonl">${icon('report')}下载 jsonl</a></div>
    </div>
    <div class="kpis">
      ${[[st.n_records, '测试记录'], [st.n_drugs, '药物（含 2 个方剂）'], [st.n_categories, '功效类别'], [st.n_disease_systems, '疾病系统'], [st.n_ingredients, '不同活性成分']]
        .map(([v, l], i) => `<div class="kpi" style="animation-delay:${i * 0.05}s"><div class="v">${fmtInt(v)}</div><div class="l">${l}</div></div>`).join('')}
    </div>
    <div class="grid-2">
      <div class="chart-card"><div class="chart-head"><b>药物功效类别分布</b><span class="muted">《中药学》分类 · 记录数</span></div><div id="ds-cat" class="chart"></div></div>
      <div class="chart-card"><div class="chart-head"><b>疾病系统分布</b><span class="muted">记录数</span></div><div id="ds-sys" class="chart"></div></div>
    </div>
    <div class="grid-2">
      <div class="chart-card"><div class="chart-head"><b>评测场景</b></div><div id="ds-set" class="chart" style="height:280px"></div></div>
      <div class="chart-card"><div class="chart-head"><b>靶点-疾病证据来源</b></div><div id="ds-src" class="chart" style="height:280px"></div></div>
    </div>
    <div class="table-card">
      <div class="th">浏览测试记录
        <div class="filters" style="margin:0">
          <select class="select" id="ds-setting"><option value="">全部场景</option>${Object.entries(SET_CN).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select>
          <select class="select" id="ds-category"><option value="">全部类别</option>${Object.keys(st.by_category).map((c) => `<option>${esc(c)}</option>`).join('')}</select>
          <input class="search" id="ds-q" placeholder="搜索药物 / 成分 / 靶点 / 疾病" />
        </div></div>
      <div style="overflow:auto"><table class="data-table" id="ds-table"></table></div>
      <div class="pager" id="ds-pager"></div>
    </div></div>`;

  const bar = (id, obj, color) => {
    const e = Object.entries(obj).sort((a, b) => a[1] - b[1]);
    const c = echarts.init(document.getElementById(id), null, { renderer: 'svg' });
    charts.push(c);
    c.setOption({ grid: { left: 110, right: 40, top: 6, bottom: 20 }, tooltip: {},
      xAxis: { type: 'value', axisLabel: { color: '#8e8e93' }, splitLine: { lineStyle: { color: '#f0f0f2' } } },
      yAxis: { type: 'category', data: e.map((x) => x[0]), axisLabel: { color: '#3a3a3c', fontSize: 11.5 }, axisTick: { show: false }, axisLine: { show: false } },
      series: [{ type: 'bar', barWidth: 10, data: e.map((x) => x[1]), itemStyle: { color, borderRadius: [0, 5, 5, 0] },
        label: { show: true, position: 'right', color: '#8e8e93', fontSize: 11 } }] });
  };
  const pie = (id, obj, colors) => {
    const c = echarts.init(document.getElementById(id), null, { renderer: 'svg' });
    charts.push(c);
    c.setOption({ tooltip: { trigger: 'item' }, legend: { right: 10, top: 'middle', orient: 'vertical', textStyle: { color: '#3a3a3c' } },
      series: [{ type: 'pie', center: ['36%', '50%'], radius: ['46%', '72%'], itemStyle: { borderColor: '#fff', borderWidth: 3, borderRadius: 6 },
        label: { formatter: '{d}%', color: '#6e6e73' }, data: Object.entries(obj).map(([k, v], i) => ({ name: k, value: v, itemStyle: { color: colors[i % colors.length] } })) }] });
  };
  bar('ds-cat', st.by_category, '#0e7a5f');
  bar('ds-sys', st.by_disease_system, '#c2412d');
  const order = ['seen', 'unseen', 'formula'].filter((k) => st.by_setting[k]);
  pie('ds-set', Object.fromEntries(order.map((k) => [SET_CN[k], st.by_setting[k]])), ['#0e7a5f', '#c2412d', '#3556a8']);
  pie('ds-src', st.by_td_source, ['#b26b12', '#3556a8', '#6e56cf']);
  window.addEventListener('resize', () => charts.forEach((c) => c.resize()));

  const reload = () => { state.page = 1; loadTable(); };
  document.getElementById('ds-setting').addEventListener('change', (e) => { state.setting = e.target.value; reload(); });
  document.getElementById('ds-category').addEventListener('change', (e) => { state.category = e.target.value; reload(); });
  let t;
  document.getElementById('ds-q').addEventListener('input', (e) => { clearTimeout(t); t = setTimeout(() => { state.q = e.target.value.trim(); reload(); }, 250); });
  loadTable();
}

async function loadTable() {
  const p = new URLSearchParams({ ...state, size: 15 });
  const d = await getJSON(`/api/dataset?${p}`);
  const TAG = { seen: '', unseen: 'red', formula: 'indigo' };
  document.getElementById('ds-table').innerHTML = `<tr><th>编号</th><th>场景</th><th>四跳参考通路</th><th>证据</th><th class="num">文献</th></tr>` +
    d.rows.map((r) => `<tr><td style="font-family:var(--mono);font-size:12px;white-space:nowrap">${r.id}</td>
      <td><span class="tag ${TAG[r.setting]}">${SET_CN[r.setting]}</span><div class="muted" style="font-size:11.5px;margin-top:4px">${esc(r.drug_category)}</div></td>
      <td><div class="ds-path"><span class="ent drug">${esc(r.drug)}</span><span class="arrow">→</span>${r.via_herb ? `<span class="ent herb">${esc(r.via_herb)}</span><span class="arrow">→</span>` : ''}
        <span class="ent ingredient">${esc(r.ingredient)}</span><span class="arrow">→</span><span class="ent target">${esc(r.target)}</span><span class="arrow">→</span><span class="ent disease">${esc(r.disease)}</span></div>
        <div class="ds-exp">${esc(r.reference_explanation)}</div></td>
      <td style="white-space:nowrap"><span class="ev-chip"><b>${r.evidence.chain}</b></span><div class="muted" style="font-size:11.5px;margin-top:4px">${esc(r.evidence.target_disease_source)}</div></td>
      <td class="num" style="white-space:nowrap">${fmtInt(r.literature.ingredient_target_hits)} / ${fmtInt(r.literature.target_disease_hits)}</td></tr>`).join('');
  const pages = Math.max(1, Math.ceil(d.total / d.size));
  document.getElementById('ds-pager').innerHTML = `<span>共 ${d.total} 条 · 第 ${d.page}/${pages} 页</span>
    <button ${d.page <= 1 ? 'disabled' : ''} data-p="${d.page - 1}">上一页</button><button ${d.page >= pages ? 'disabled' : ''} data-p="${d.page + 1}">下一页</button>`;
  document.querySelectorAll('#ds-pager button').forEach((b) => b.addEventListener('click', () => { state.page = +b.dataset.p; loadTable(); }));
}
