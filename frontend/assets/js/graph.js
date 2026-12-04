// Interactive Knowledge Graph Explorer
import { esc, fmtInt, getJSON } from './core.js';
import { icon } from './icons.js';

const TYPES = { formula: ['方剂', '#6e56cf'], herb: ['药材', '#0e7a5f'], ingredient: ['活性成分', '#3556a8'],
  target: ['靶点', '#b26b12'], disease: ['疾病', '#c2412d'], efficacy: ['功效', '#70816c'] };
const PROPS = { cn: '中文名', en: '英文名', pinyin: '拼音', name: '名称', symbol: '基因符号', category: '分类', efficacy: '功效' };
let chart, current = 'herb:H336', graphRequest = 0, searchRequest = 0;

export async function renderGraph() {
  const root = document.getElementById('graph-root');
  root.innerHTML = `<div class="graph-page">
    <div class="hero-eyebrow">TCMSP KNOWLEDGE ATLAS</div><h2 class="page-h">知识图谱</h2>
    <p class="page-p">从一味药出发，浏览方剂、药材、活性成分、靶点、疾病与功效之间已经收录的关系。</p>
    <div id="graph-stats" class="graph-stats"></div>
    <div class="graph-toolbar">
      <form id="graph-search-form" class="graph-search-form"><select id="graph-kind" class="select" aria-label="实体类型"><option value="">全部实体</option>${Object.entries(TYPES).map(([key, [name]]) => `<option value="${key}">${name}</option>`).join('')}</select>
        <input id="graph-q" class="search" placeholder="搜索名称、拼音、基因或实体 ID" aria-label="搜索图谱实体" /><button class="primary-btn">${icon('search')}搜索</button></form>
      <div class="graph-options"><label>展开 <select id="graph-depth" class="select"><option value="1">1 层</option><option value="2">2 层</option><option value="3" selected>3 层</option><option value="4">4 层</option></select></label>
        <select id="graph-direction" class="select" aria-label="关系方向"><option value="outgoing">下游关系</option><option value="incoming">上游关系</option><option value="both">双向关系</option></select>
        <button id="graph-reset" class="ghost-btn">重置视图</button></div>
    </div>
    <div class="graph-layout">
      <aside class="graph-browser"><h3>实体检索 <span id="graph-search-count"></span></h3><div id="graph-results" aria-live="polite"></div></aside>
      <div class="graph-canvas-panel"><div class="graph-canvas-head"><b id="graph-focus">人参</b><span>拖动平移 · 滚轮缩放 · 点击节点查看详情</span></div>
        <div id="kg-chart" role="img" aria-label="现有中药知识图谱关系网络"></div><p id="graph-status" role="status"></p></div>
      <aside id="graph-detail" class="graph-detail"></aside>
    </div>
    <div class="graph-legend">${Object.values(TYPES).map(([name, color]) => `<span><i style="background:${color}"></i>${name}</span>`).join('')}<span class="graph-source">Knowledge Base: TCMSP + UniProt + Open Targets</span></div>
  </div>`;
  chart = echarts.init(document.getElementById('kg-chart'), null, { renderer: 'canvas' });
  new ResizeObserver(() => chart.resize()).observe(document.getElementById('kg-chart'));
  chart.on('click', (event) => { if (event.dataType === 'node') showDetail(event.data); });
  chart.on('dblclick', (event) => { if (event.dataType === 'node') loadGraph(event.data.id); });
  document.getElementById('graph-search-form').addEventListener('submit', (event) => { event.preventDefault(); search(); });
  document.getElementById('graph-kind').addEventListener('change', search);
  document.getElementById('graph-depth').addEventListener('change', () => loadGraph(current));
  document.getElementById('graph-direction').addEventListener('change', () => loadGraph(current));
  document.getElementById('graph-reset').addEventListener('click', () => loadGraph(current));
  document.getElementById('graph-results').addEventListener('click', (event) => {
    const button = event.target.closest('[data-node]');
    if (button) loadGraph(button.dataset.node);
  });
  await Promise.all([search(), loadGraph(current)]);
}

async function search() {
  const request = ++searchRequest;
  const target = document.getElementById('graph-results');
  const params = new URLSearchParams({ q: document.getElementById('graph-q').value.trim(), kind: document.getElementById('graph-kind').value });
  try {
    const result = await getJSON(`/api/graph/search?${params}`);
    if (request !== searchRequest) return;
    document.getElementById('graph-search-count').textContent = `${fmtInt(result.total)} 项`;
    target.innerHTML = result.nodes.map((node) => `<button class="graph-result" data-node="${esc(node.id)}"><i style="background:${TYPES[node.type][1]}"></i><span><b>${esc(node.name)}</b><small>${TYPES[node.type][0]} · ${esc(node.entity_id)}</small></span></button>`).join('') || '<p class="graph-empty">未找到匹配实体，请尝试其他名称或类型。</p>';
    if (result.total > result.nodes.length) target.insertAdjacentHTML('beforeend', '<p class="graph-empty">显示前 30 项，可输入更完整的名称筛选。</p>');
  } catch (e) {
    if (request === searchRequest) target.innerHTML = '<p class="graph-empty">检索暂时不可用，请重新搜索。</p>';
  }
}

function showDetail(node) {
  document.getElementById('graph-detail').innerHTML = `<span class="tag">${TYPES[node.type][0]}</span><h3>${esc(node.name)}</h3>
    <p class="graph-node-id">${esc(node.entity_id)}</p><dl><dt>关联关系</dt><dd>${fmtInt(node.degree)} 条</dd>${Object.entries(node.properties).map(([key, value]) => `<dt>${PROPS[key] || esc(key)}</dt><dd>${esc(value)}</dd>`).join('')}</dl>
    <button id="graph-expand" class="ghost-btn">以此节点展开 ${icon('arrow-right')}</button>`;
  document.getElementById('graph-expand').addEventListener('click', () => loadGraph(node.id));
}

async function loadGraph(node) {
  const request = ++graphRequest;
  const status = document.getElementById('graph-status');
  status.textContent = '正在加载关系网络…';
  chart.showLoading({ color: '#0e7a5f', text: '加载图谱' });
  const params = new URLSearchParams({ node, depth: document.getElementById('graph-depth').value,
    direction: document.getElementById('graph-direction').value });
  try {
    const data = await getJSON(`/api/graph?${params}`);
    if (request !== graphRequest) return;
    current = node;
    const center = data.nodes.find((n) => n.id === node);
    document.getElementById('graph-focus').textContent = center.name;
    document.getElementById('graph-stats').innerHTML = Object.entries(TYPES).map(([key, [name, color]]) => `<div><i style="background:${color}"></i><b>${fmtInt(data.stats.by_type[key])}</b><span>${name}</span></div>`).join('');
    chart.setOption({ animationDuration: 450,
      tooltip: { formatter: (p) => p.dataType === 'edge' ? `${esc(p.data.relation)}<br/>来源：${esc(p.data.evidence)}` : `${esc(p.data.name)}<br/>${TYPES[p.data.type][0]} · ${fmtInt(p.data.degree)} 条关系` },
      series: [{ type: 'graph', layout: 'force', roam: true, draggable: true, zoom: 0.7,
        force: { repulsion: 210, edgeLength: [45, 95], gravity: 0.09, layoutAnimation: false },
        emphasis: { focus: 'adjacency', label: { show: true } },
        label: { show: data.nodes.length < 60, position: 'right', fontSize: 11, color: '#3a3a3c', formatter: (p) => p.data.name.length > 14 ? `${p.data.name.slice(0, 14)}…` : p.data.name },
        lineStyle: { color: 'source', opacity: 0.24, curveness: 0.08 }, edgeSymbol: ['none', 'arrow'], edgeSymbolSize: 5,
        data: data.nodes.map((n) => ({ ...n, symbolSize: n.id === node ? 36 : 11 + Math.min(12, Math.log2(n.degree + 1)),
          itemStyle: { color: TYPES[n.type][1], borderWidth: n.id === node ? 5 : 1.5, borderColor: n.id === node ? '#dcefe8' : '#fff' },
          label: n.id === node ? { show: true, fontWeight: 'bold', fontSize: 14 } : undefined })), links: data.links }],
    }, true);
    status.textContent = `当前展示 ${data.nodes.length} 个节点、${data.links.length} 条关系${data.truncated ? ' · 为便于浏览，已选取部分邻居；可切换方向或以节点继续展开' : ''}。`;
    showDetail(center);
  } catch (e) {
    if (request === graphRequest) status.textContent = '图谱加载失败，请重新搜索或重置视图。';
  } finally {
    if (request === graphRequest) chart.hideLoading();
  }
}
