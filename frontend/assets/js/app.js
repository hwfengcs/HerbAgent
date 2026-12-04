// 应用入口：路由、侧栏、全局设置
import { getJSON, esc, fmtInt, settings } from './core.js';
import { hydrateIcons, icon } from './icons.js';
import { initWorkbench, runDemo } from './workbench.js';
import { initArchitecture } from './architecture.js';
import { renderDiscovery } from './discovery.js';
import { renderEvaluation } from './evaluation.js';
import { renderDataset } from './dataset.js';
import { renderGraph } from './graph.js';

const PAGES = {
  workbench: ['分析工作台', '药物 → 活性成分 → 靶点 → 疾病'],
  discovery: ['重定位与协同', '反向疾病筛选 · Menche-Cheng s_AB 网络协同'],
  architecture: ['智能体架构', '7 个智能体 · 17 个工具 · 3 类数据源'],
  evaluation: ['基准评测', '多系统对比 · 消融实验 · LLM 评审'],
  dataset: ['测试数据集', '分层抽样 · 文献佐证'],
  graph: ['知识图谱', '已有实体与关系 · 交互探索'],
};
const loaded = new Set();

function route() {
  const page = (location.hash.replace('#/', '') || 'workbench').split('?')[0];
  const p = PAGES[page] ? page : 'workbench';
  document.querySelectorAll('.page').forEach((s) => s.classList.toggle('on', s.id === `page-${p}`));
  document.querySelectorAll('.nav-item').forEach((a) => a.classList.toggle('on', a.dataset.page === p));
  document.getElementById('page-title').textContent = PAGES[p][0];
  document.getElementById('page-sub').textContent = PAGES[p][1];
  document.querySelector('.top-actions').style.visibility = p === 'workbench' ? 'visible' : 'hidden';
  if (!loaded.has(p)) {
    loaded.add(p);
    if (p === 'discovery') renderDiscovery();
    if (p === 'evaluation') renderEvaluation();
    if (p === 'dataset') renderDataset();
    if (p === 'graph') renderGraph();
  }
}

function segmented(id, key) {
  const el = document.getElementById(id);
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    el.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
    settings[key] = b.dataset.v;
  });
}

async function main() {
  hydrateIcons();
  const [meta, demoList] = await Promise.all([getJSON('/api/meta'), getJSON('/api/demos').catch(() => ({ demos: [] }))]);
  const demos = demoList.demos || [];
  document.getElementById('model-name').textContent = meta.model;
  const k = meta.kg;
  document.getElementById('kg-mini').innerHTML = `TCMSP 图谱 · ${fmtInt(k.herbs)} 药材 · ${fmtInt(k.ingredients)} 成分<br/>${fmtInt(k.targets)} 靶点 · ${fmtInt(k.diseases)} 疾病`;

  const list = document.getElementById('demo-list');
  list.innerHTML = demos.map((d) => {
    const img = d.pinyin ? `<img class="demo-thumb" src="/assets/herbs/${d.pinyin}.jpg"/>` : `<div class="demo-thumb formula">${icon(d.seen === false ? 'branch' : 'pill')}</div>`;
    return `<button class="demo-item" data-id="${d.id}">${img}<div class="demo-meta"><div class="demo-title">${esc(d.title)}</div>
      <div class="demo-sub">${esc(d.subtitle || '')}</div></div></button>`;
  }).join('') || '<div class="muted" style="font-size:12px;padding:0 10px">暂无演示案例</div>';
  list.addEventListener('click', (e) => {
    const b = e.target.closest('.demo-item');
    if (!b) return;
    list.querySelectorAll('.demo-item').forEach((x) => x.classList.toggle('on', x === b));
    runDemo(b.dataset.id);
  });

  segmented('thinking-seg', 'thinking');
  segmented('engine-seg', 'engine');
  initWorkbench(meta);
  initArchitecture(meta, demos, (id) => runDemo(id, { navigate: false }));
  window.addEventListener('hashchange', route);
  route();
  const qs = location.hash.split('?')[1];
  if (qs) {
    const demoId = new URLSearchParams(qs).get('demo');
    if (demoId) runDemo(demoId);
  }
  hydrateIcons();
}

main();
