// 智能体架构可视化：分层布局 + 实时点亮 + 工具调用粒子动画
import { AGENTS, TOOL_CAT_CN, bus, esc, getJSON, pct } from './core.js';
import { ICON_PATHS, icon } from './icons.js';

const NS = 'http://www.w3.org/2000/svg';
const W = 1200;
// 节点坐标（viewBox 1200×760）。五个推理智能体位于以共享黑板为圆心、半径 172 的环上
const C = [568, 330], R = 172;
const ring = (deg) => [Math.round(C[0] + R * Math.cos(deg * Math.PI / 180)), Math.round(C[1] + R * Math.sin(deg * Math.PI / 180))];
const POS = {
  user: [70, 330], planner: [214, 330], memory: [214, 166],
  similarity: ring(180), generation: ring(240), ranking: ring(300), reflection: ring(0), evolution: ring(90),
  meta_review: [928, 330], report: [1104, 330], board: C, llm: [604, 62],
};
const TOOLBOX = { kg: [338, 646], bio: [604, 646], literature: [870, 646] };
const CAT_COLOR = { kg: '#0e7a5f', bio: '#6e56cf', literature: '#d9822b', llm: '#1d1d1f' };
// [起点, 终点, 标签, 弯曲度 或 自定义路径]
const EDGES = [
  ['user', 'planner', '', 0], ['planner', 'similarity', '', 0], ['planner', 'generation', '', -46],
  ['similarity', 'generation', '', -34], ['generation', 'ranking', '', -26], ['ranking', 'reflection', '', -34],
  ['reflection', 'evolution', '', -40], ['evolution', 'ranking', '修订后重排', 38], ['ranking', 'meta_review', '', -34],
  ['meta_review', 'report', '', 0], ['memory', 'planner', '范例检索', 0],
  ['meta_review', 'memory', '写入经验', 'M928,300 C928,84 330,84 262,150'],
];

let svg, arch, nodes = {}, edges = [], stats, logEl, current = null;

const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (parent) parent.appendChild(e);
  return e;
};

function iconSvg(name, x, y, size, color, parent) {
  const g = el('svg', { x, y, width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: color,
    'stroke-width': 1.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, parent);
  g.innerHTML = ICON_PATHS[name] || ICON_PATHS.sparkle;
  return g;
}

function curve(a, b, bend = 0) {
  const [x1, y1] = POS[a] || a, [x2, y2] = POS[b] || b;
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const cx = mx - (dy / len) * bend, cy = my + (dx / len) * bend;
  return `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`;
}

// ------------------------------------------------------------------ 绘制
function draw() {
  svg.innerHTML = '';
  const defs = el('defs', {}, svg);
  defs.innerHTML = `
    <filter id="soft" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#000" flood-opacity="0.07"/></filter>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9" fill="none" stroke="rgba(0,0,0,.35)" stroke-width="1.6" stroke-linecap="round"/></marker>
    <marker id="arr-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9" fill="none" stroke="#0e7a5f" stroke-width="1.8" stroke-linecap="round"/></marker>
    <radialGradient id="boardg" cx="50%" cy="40%" r="65%"><stop offset="0%" stop-color="#ffffff"/><stop offset="100%" stop-color="#f1f6f4"/></radialGradient>`;

  // 层标签
  [['LLM 底座', 28, 66], ['协调层 · 推理层', 28, 250], ['工具层', 28, 612], ['数据层', 28, 726]].forEach(([t, x, y]) => {
    const tx = el('text', { x, y, 'font-size': 11, fill: '#a1a1a6', 'letter-spacing': '0.08em', 'font-weight': 600 }, svg);
    tx.textContent = t;
  });
  el('line', { x1: 28, x2: W - 28, y1: 590, y2: 590, stroke: 'rgba(0,0,0,.06)', 'stroke-dasharray': '3 5' }, svg);

  // LLM 底座
  const llm = el('g', { class: 'arch-node', 'data-id': 'llm' }, svg);
  el('rect', { x: 330, y: 36, width: 548, height: 54, rx: 16, class: 'card' }, llm);
  el('rect', { x: 330, y: 36, width: 548, height: 54, rx: 16, class: 'halo', style: 'transform-box:fill-box;transform-origin:center' }, llm);
  iconSvg('llm', 350, 50, 26, '#1d1d1f', llm);
  const lt = el('text', { x: 388, y: 60, 'font-size': 14.5, 'font-weight': 650, fill: '#1d1d1f' }, llm);
  lt.textContent = `LLM Backbone · ${arch._model || 'OpenAI-Compatible'}`;
  const ls = el('text', { x: 388, y: 77, 'font-size': 11.5, fill: '#8e8e93' }, llm);
  ls.textContent = '思考模式路由：快思考 · 标准 · 慢思考（按任务难度自动切换）';
  ['快', '标准', '慢'].forEach((m, i) => {
    const gx = 724 + i * 50;
    el('rect', { x: gx, y: 52, width: 44, height: 22, rx: 7, fill: ['#eef2f6', '#ecf0f9', '#fbecea'][i] }, llm);
    const t = el('text', { x: gx + 22, y: 67, 'font-size': 11, 'text-anchor': 'middle', fill: ['#4a5b70', '#3556a8', '#c2412d'][i], 'font-weight': 600 }, llm);
    t.textContent = m;
  });
  nodes.llm = llm;

  // 环形导轨：生成—辩论—演化闭环
  el('circle', { cx: C[0], cy: C[1], r: R, fill: 'none', stroke: 'rgba(14,122,95,.16)', 'stroke-width': 1.2, 'stroke-dasharray': '2 6' }, svg);
  // 环左下方沿弧排布的标注（160° → 112°）
  const r2 = R + 16, pt = (deg) => [C[0] + r2 * Math.cos(deg * Math.PI / 180), C[1] + r2 * Math.sin(deg * Math.PI / 180)];
  const [ax, ay] = pt(160), [bx, by] = pt(112);
  el('path', { id: 'ring-arc', d: `M${ax},${ay} A${r2},${r2} 0 0,0 ${bx},${by}`, fill: 'none' }, svg);
  const rt = el('text', { 'font-size': 10.5, fill: 'rgba(14,122,95,.6)', 'letter-spacing': '0.25em' }, svg);
  rt.innerHTML = '<textPath href="#ring-arc" startOffset="50%" text-anchor="middle">生成 · 辩论 · 演化</textPath>';

  // 共享黑板
  const board = el('g', { 'data-id': 'board' }, svg);
  el('circle', { cx: POS.board[0], cy: POS.board[1], r: 64, fill: 'url(#boardg)', stroke: 'rgba(14,122,95,.22)', 'stroke-dasharray': '4 5' }, board);
  const bt = el('text', { x: POS.board[0], y: POS.board[1] - 16, 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 650, fill: '#0e7a5f' }, board);
  bt.textContent = '共享黑板';
  const bs = el('text', { x: POS.board[0], y: POS.board[1] + 2, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#8e8e93' }, board);
  bs.textContent = '假设池';
  const bn = el('text', { x: POS.board[0], y: POS.board[1] + 32, 'text-anchor': 'middle', 'font-size': 26, fill: '#1d1d1f', 'font-family': 'Instrument Serif, serif', id: 'board-count' }, board);
  bn.textContent = '—';
  nodes.board = board;

  // 边
  edges = EDGES.map(([a, b, label, bend]) => {
    const d = typeof bend === 'string' ? bend : trimmed(a, b, bend);
    const p = el('path', { d, class: 'arch-edge', 'marker-end': 'url(#arr)' }, svg);
    if (a === 'planner' && b === 'similarity') p.setAttribute('stroke-dasharray', '4 4');  // 条件边：仅未收录药物
    if (label) {
      const m = p.getPointAtLength(p.getTotalLength() * (a === 'evolution' ? 0.22 : 0.5));
      const off = a === 'evolution' ? [10, 4] : a === 'meta_review' ? [0, -8] : a === 'memory' ? [8, 4] : [0, -9];
      const t = el('text', { x: m.x + off[0], y: m.y + off[1], 'text-anchor': a === 'evolution' || a === 'memory' ? 'start' : 'middle',
        'font-size': 10.5, fill: '#a1a1a6' }, svg);
      t.textContent = label;
    }
    return { a, b, p };
  });

  // 工具总线
  el('path', { d: 'M338,574 L870,574', stroke: 'rgba(0,0,0,.08)', 'stroke-width': 1.5, fill: 'none', 'stroke-dasharray': '2 6' }, svg);
  const bl = el('text', { x: 604, y: 568, 'text-anchor': 'middle', 'font-size': 10, fill: '#b0b0b5', 'letter-spacing': '0.1em' }, svg);
  bl.textContent = '工具调用总线';

  // 智能体与端点
  agentNode('planner'); ['similarity', 'generation', 'ranking', 'reflection', 'evolution'].forEach(agentNode); agentNode('meta_review');
  endpoint('user', '用户问题', 'user', '#1d1d1f');
  endpoint('report', '解析报告', 'report', '#c2412d');
  endpoint('memory', '记忆存储', 'memory', '#6e6e73', 108);

  // 工具箱
  const toolsByCat = { kg: [], bio: [], literature: [] };
  (arch.tools || []).forEach((t) => toolsByCat[t.category]?.push(t));
  Object.entries(TOOLBOX).forEach(([cat, [x, y]]) => {
    const g = el('g', { class: 'arch-node toolbox', 'data-id': `tool-${cat}` }, svg);
    const w = 246, h = 72;
    el('rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 16, class: 'card' }, g);
    el('rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 16, class: 'halo', style: `stroke:${CAT_COLOR[cat]};transform-box:fill-box;transform-origin:center` }, g);
    el('rect', { x: x - w / 2 + 14, y: y - 24, width: 30, height: 30, rx: 9, fill: CAT_COLOR[cat], 'fill-opacity': 0.1 }, g);
    iconSvg(cat, x - w / 2 + 19, y - 19, 20, CAT_COLOR[cat], g);
    const t = el('text', { x: x - w / 2 + 54, y: y - 6, 'font-size': 13.5, 'font-weight': 650, fill: '#1d1d1f' }, g);
    t.textContent = `${TOOL_CAT_CN[cat]}工具`;
    const n = el('text', { x: x + w / 2 - 14, y: y - 6, 'font-size': 11, fill: '#8e8e93', 'text-anchor': 'end' }, g);
    n.textContent = `${toolsByCat[cat].length} 个`;
    const s = el('text', { x: x - w / 2 + 54, y: y + 13, 'font-size': 11, fill: '#6e6e73' }, g);
    s.textContent = toolsByCat[cat].slice(0, 3).map((x) => x.label).join(' · ') + (toolsByCat[cat].length > 3 ? ' 等' : '');
    g.addEventListener('click', () => showTools(cat, toolsByCat[cat]));
    nodes[`tool-${cat}`] = g;
  });
  // 数据层
  const DATA = [['TCMSP 知识图谱', 338, '504 药材 · 1.4 万成分'], ['UniProt · PubChem · STRING', 522, '靶点 / 成分 / 互作'],
    ['KEGG · GO · AlphaFold', 686, '通路 / 功能 / 结构'], ['Europe PMC · PubMed', 870, '文献共现证据']];
  [[338, 338], [604, 522], [604, 686], [870, 870]].forEach(([x1, x2]) =>
    el('path', { d: `M${x1},684 L${x2},704`, stroke: 'rgba(0,0,0,.08)', 'stroke-width': 1, fill: 'none' }, svg));
  DATA.forEach(([t, x, s]) => {
    const g = el('g', {}, svg);
    el('rect', { x: x - 77, y: 704, width: 154, height: 38, rx: 10, fill: '#fafafb', stroke: 'rgba(0,0,0,.06)' }, g);
    const a = el('text', { x, y: 721, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 600, fill: '#3a3a3c' }, g);
    a.textContent = t;
    const b = el('text', { x, y: 735, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#a1a1a6' }, g);
    b.textContent = s;
  });
}

function trimmed(a, b, bend) {
  // 让连线从节点边缘出发（节点卡片约 150×58）
  const [x1, y1] = POS[a], [x2, y2] = POS[b];
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const pad = (n) => (['user', 'report', 'memory'].includes(n) ? 46 : Math.abs(dx) / len > 0.6 ? 80 : 36);
  const s = [x1 + dx / len * pad(a), y1 + dy / len * pad(a)], e = [x2 - dx / len * pad(b), y2 - dy / len * pad(b)];
  return curve(s, e, bend);
}

function agentNode(id) {
  const [x, y] = POS[id];
  const a = AGENTS[id];
  const g = el('g', { class: 'arch-node agent', 'data-id': id, transform: `translate(${x},${y})` }, svg);
  el('rect', { x: -78, y: -30, width: 156, height: 60, rx: 15, class: 'card' }, g);
  el('rect', { x: -78, y: -30, width: 156, height: 60, rx: 15, class: 'halo', style: 'transform-box:fill-box;transform-origin:center' }, g);
  el('rect', { x: -66, y: -18, width: 36, height: 36, rx: 11, fill: a.color, 'fill-opacity': 0.1, class: 'icon-bg' }, g);
  iconSvg(a.icon, -59, -11, 22, a.color, g);
  const t = el('text', { x: -20, y: -2, 'font-size': 14, 'font-weight': 650, fill: '#1d1d1f' }, g);
  t.textContent = a.label;
  const s = el('text', { x: -20, y: 15, 'font-size': 11, fill: '#8e8e93', 'letter-spacing': '0.03em' }, g);
  s.textContent = a.en;
  const st = el('circle', { cx: 66, cy: -18, r: 4, fill: '#d1d1d6', class: 'state-dot' }, g);
  g.addEventListener('click', () => showAgent(id));
  nodes[id] = g;
  nodes[id].dot = st;
}

function endpoint(id, label, ic, color, w = 92) {
  const [x, y] = POS[id];
  const g = el('g', { class: 'arch-node', 'data-id': id, transform: `translate(${x},${y})` }, svg);
  el('rect', { x: -w / 2, y: -21, width: w, height: 42, rx: 21, class: 'card' }, g);
  el('rect', { x: -w / 2, y: -21, width: w, height: 42, rx: 21, class: 'halo', style: 'transform-box:fill-box;transform-origin:center' }, g);
  iconSvg(ic, -w / 2 + 12, -9, 18, color, g);
  const t = el('text', { x: -w / 2 + 36, y: 5, 'font-size': 12.5, 'font-weight': 600, fill: '#1d1d1f' }, g);
  t.textContent = label;
  nodes[id] = g;
}

// ------------------------------------------------------------------ 侧栏
function sideDefault() {
  const agents = arch.agents || [];
  document.getElementById('arch-side').innerHTML = `
    <div class="side-card"><h4>${icon('sparkle')}运行状态</h4>
      <div class="kv"><div><b id="s-agent">—</b><span>当前智能体</span></div><div><b id="s-llm">0</b><span>LLM 调用</span></div>
      <div><b id="s-tool">0</b><span>工具调用</span></div><div><b id="s-hyp">0</b><span>候选假设</span></div></div></div>
    <div class="side-card"><h4>${icon('report')}事件日志</h4><div class="log" id="arch-log"><div class="muted">点击“回放协作过程”或在工作台发起分析</div></div></div>
    <div class="side-card" id="arch-detail"><h4>${icon('network')}节点说明</h4>
      <p>点击任一智能体或工具箱查看职责与可用工具。共 ${agents.length} 个智能体、${(arch.tools || []).length} 个工具。</p></div>`;
  stats = { llm: 0, tool: 0 };
  logEl = document.getElementById('arch-log');
}

function showAgent(id) {
  const a = (arch.agents || []).find((x) => x.id === id);
  if (!a) return;
  const toolLabels = (a.tools || []).map((t) => (arch.tools.find((x) => x.name === t) || { label: t }));
  const MODE = { planner: '快思考（解析）', similarity: '慢思考（泛化推断）', generation: '快思考（知识先验）', ranking: '快思考（锦标赛重排）',
    reflection: '标准 / 慢思考（审稿核验）', evolution: '无需 LLM（算法变异+选择）', meta_review: '快思考（报告撰写）' };
  document.getElementById('arch-detail').innerHTML = `<h4><span class="avatar" style="width:26px;height:26px;background:${AGENTS[id].color}">${icon(AGENTS[id].icon)}</span>${a.label}</h4>
    <p>${esc(a.role)}</p><div class="tool-tags">${toolLabels.map((t) => `<span class="call ${t.category || 'kg'}">${esc(t.label)}</span>`).join('') || '<span class="muted" style="font-size:12px">不直接调用外部工具</span>'}</div>
    <p style="margin-top:10px;font-size:12px">思考模式：${MODE[id] || '—'}</p>`;
}

function showTools(cat, tools) {
  document.getElementById('arch-detail').innerHTML = `<h4>${icon(cat)}${TOOL_CAT_CN[cat]}工具 · ${tools.length} 个</h4>
    <div class="proc-list">${tools.map((t) => `<div style="font-size:12.5px"><b>${esc(t.label)}</b> <span class="muted" style="font-family:var(--mono);font-size:11px">${t.name}</span><div class="muted" style="font-size:12px">${esc(t.description)}</div></div>`).join('')}</div>`;
}

function log(html) {
  if (!logEl) return;
  if (logEl.querySelector('.muted')) logEl.innerHTML = '';
  logEl.insertAdjacentHTML('afterbegin', `<div>${html}</div>`);
  while (logEl.children.length > 60) logEl.lastChild.remove();
}
const setText = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };

// ------------------------------------------------------------------ 动画
function particle(from, to, color, dur = 750) {
  if (!svg || !svg.isConnected) return;
  const [x1, y1] = typeof from === 'string' ? POS[from] : from;
  const [x2, y2] = to;
  const path = el('path', { d: curve([x1, y1], [x2, y2], (x2 > x1 ? -1 : 1) * 40), fill: 'none', stroke: 'none' }, svg);
  const dot = el('circle', { r: 4.5, fill: color, opacity: 0.95 }, svg);
  const trail = el('circle', { r: 9, fill: color, opacity: 0.15 }, svg);
  const L = path.getTotalLength();
  const t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / dur);
    const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    const p = path.getPointAtLength(L * e);
    dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y);
    trail.setAttribute('cx', p.x); trail.setAttribute('cy', p.y);
    if (k < 1) requestAnimationFrame(step);
    else { path.remove(); dot.remove(); trail.remove(); }
  };
  requestAnimationFrame(step);
}

function pulse(id) {
  const n = nodes[id];
  if (!n) return;
  n.classList.add('active');
  clearTimeout(n._t);
  n._t = setTimeout(() => n.classList.remove('active'), 900);
}

function setActive(id) {
  Object.entries(nodes).forEach(([k, n]) => { if (AGENTS[k]) n.classList.remove('active'); });
  const n = nodes[id];
  if (!n) return;
  n.classList.add('active');
  n.dot?.setAttribute('fill', '#12a07c');
  edges.forEach((e) => {
    if (e.b === id && (e.a === current || e.a === 'user' || !current)) {
      e.p.classList.add('lit', 'flow');
      e.p.setAttribute('marker-end', 'url(#arr-on)');
      setTimeout(() => e.p.classList.remove('flow'), 2200);
    }
  });
  current = id;
}

function reset() {
  Object.values(nodes).forEach((n) => { n.classList.remove('active', 'done'); n.dot?.setAttribute('fill', '#d1d1d6'); });
  edges.forEach((e) => { e.p.classList.remove('lit', 'flow'); e.p.setAttribute('marker-end', 'url(#arr)'); });
  current = null;
  stats = { llm: 0, tool: 0 };
  ['s-llm', 's-tool'].forEach((x) => setText(x, '0'));
  setText('s-agent', '—'); setText('s-hyp', '0'); setText('board-count', '—');
  if (logEl) logEl.innerHTML = '';
}

function onEvent(ev) {
  if (!svg) return;
  const a = ev.agent;
  switch (ev.type) {
    case 'run_start':
      reset(); pulse('user'); edges.find((e) => e.a === 'user')?.p.classList.add('lit', 'flow');
      log(`<b>用户</b> ${esc(ev.query)}`); break;
    case 'agent_start':
      if (AGENTS[a] && nodes[a]) { setActive(a); setText('s-agent', AGENTS[a].short); log(`<b>${AGENTS[a].label}</b> ${esc(ev.title || '')}`); }
      if (a === 'planner') edges.filter((e) => e.a === 'memory').forEach((e) => e.p.classList.add('lit'));
      break;
    case 'agent_end':
      if (nodes[a]) { nodes[a].classList.remove('active'); nodes[a].classList.add('done'); } break;
    case 'tool_call': {
      stats.tool += 1; setText('s-tool', stats.tool);
      const src = nodes[a] ? a : 'planner';
      const box = TOOLBOX[ev.category] || TOOLBOX.kg;
      particle(src, [box[0], box[1] - 38], CAT_COLOR[ev.category] || CAT_COLOR.kg);
      setTimeout(() => pulse(`tool-${ev.category}`), 600);
      if (stats.tool % 3 === 1 || ev.category !== 'literature') log(`<span style="color:${CAT_COLOR[ev.category]}">●</span> ${esc(ev.label)}`);
      break;
    }
    case 'llm_call':
      stats.llm += 1; setText('s-llm', stats.llm);
      particle(nodes[a] ? a : 'planner', [POS.llm[0], POS.llm[1] + 28], CAT_COLOR.llm, 650);
      setTimeout(() => pulse('llm'), 550);
      break;
    case 'hypotheses': setText('s-hyp', ev.total); setText('board-count', ev.total); pulse('board'); break;
    case 'review': log(`<b>反思</b> 保留 ${ev.counts.keep} · 修订 ${ev.counts.revise} · 拒绝 ${ev.counts.reject}`); break;
    case 'final':
      Object.entries(nodes).forEach(([k, n]) => { if (AGENTS[k]) { n.classList.remove('active'); } });
      edges.filter((e) => e.b === 'report' || e.b === 'memory').forEach((e) => { e.p.classList.add('lit', 'flow'); e.p.setAttribute('marker-end', 'url(#arr-on)'); });
      pulse('report'); setText('s-agent', '完成');
      log(`<b>完成</b> 输出 ${(ev.result?.answer?.paths || []).length} 条通路 · ${ev.result?.latency_s ?? ''}s`);
      break;
    default: break;
  }
}

// ------------------------------------------------------------------ 与 ReAct 对比
async function renderCompare() {
  let m = {};
  try { m = (await getJSON('/api/eval')).metrics || {}; } catch (e) { /* 评测尚未运行 */ }
  const mas = m.mas?.overall, rea = m.react?.overall;
  const row = (k, l, f = pct) => (mas && rea ? `<tr><td>${l}</td><td class="num ${mas[k] >= rea[k] ? 'win' : ''}">${f(mas[k])}</td><td class="num ${rea[k] > mas[k] ? 'win' : ''}">${f(rea[k])}</td></tr>` : '');
  const mini = (title, sub, body) => `<div class="cmp-card"><h4>${title}</h4><div class="sub">${sub}</div>${body}</div>`;
  const masSvg = `<svg viewBox="0 0 360 150" width="100%"><g font-size="11" font-family="Geist, PingFang SC, Microsoft YaHei">
    ${['规划', '生成', '排名', '反思', '演化', '元评审'].map((t, i) => `<rect x="${8 + i * 58}" y="52" width="50" height="34" rx="9" fill="#fff" stroke="rgba(0,0,0,.12)"/><text x="${33 + i * 58}" y="73" text-anchor="middle" fill="#1d1d1f">${t}</text>`).join('')}
    ${[0, 1, 2, 3, 4].map((i) => `<path d="M${58 + i * 58},69 L${66 + i * 58},69" stroke="#0e7a5f" stroke-width="1.5"/>`).join('')}
    <path d="M240,52 C240,24 150,24 150,52" fill="none" stroke="#6e56cf" stroke-width="1.4" stroke-dasharray="3 3"/><text x="195" y="22" text-anchor="middle" fill="#6e56cf" font-size="10">生成-辩论-演化闭环</text>
    <rect x="60" y="112" width="240" height="26" rx="8" fill="#fafafb" stroke="rgba(0,0,0,.06)"/><text x="180" y="129" text-anchor="middle" fill="#6e6e73">按职责分配工具：图谱 · 生物学 · 文献</text></g></svg>`;
  const reactSvg = `<svg viewBox="0 0 360 150" width="100%"><g font-size="11" font-family="Geist, PingFang SC, Microsoft YaHei">
    <circle cx="120" cy="70" r="44" fill="none" stroke="rgba(0,0,0,.12)" stroke-dasharray="4 4"/>
    <text x="120" y="22" text-anchor="middle" fill="#1d1d1f">Thought</text><text x="172" y="104" text-anchor="middle" fill="#1d1d1f">Action</text><text x="66" y="104" text-anchor="middle" fill="#1d1d1f">Observation</text>
    <rect x="96" y="56" width="48" height="28" rx="8" fill="#1d1d1f"/><text x="120" y="74" text-anchor="middle" fill="#fff">单智能体</text>
    <rect x="216" y="40" width="128" height="62" rx="10" fill="#fafafb" stroke="rgba(0,0,0,.06)"/><text x="280" y="66" text-anchor="middle" fill="#6e6e73">全部 17 个工具</text><text x="280" y="84" text-anchor="middle" fill="#a1a1a6">由模型自主选择</text>
    <path d="M166,70 L214,70" stroke="#8e8e93" stroke-width="1.4"/></g></svg>`;
  document.getElementById('compare-grid').innerHTML =
    mini('多智能体（本系统）', '固定分工 · 共享黑板 · 多轮审稿演化', masSvg) +
    mini('ReAct 基线', 'Yao et al. 2023 · 推理-行动交替的单智能体', reactSvg) +
    `<div class="cmp-card"><h4>架构差异与实测对比</h4><div class="sub">相同模型（deepseek-flash）与相同工具集</div>
     <table class="cmp-table"><tr><th>维度</th><th>多智能体</th><th>ReAct</th></tr>
     <tr><td>任务分解</td><td>七个专职智能体，流程可控</td><td>模型自主规划，路径不定</td></tr>
     <tr><td>候选覆盖</td><td>图谱束搜索覆盖全部候选</td><td>受上下文与步数限制</td></tr>
     <tr><td>证据核验</td><td>文献+富集+PPI 系统核验，多轮审稿</td><td>按需零散调用</td></tr>
     <tr><td>未收录药物</td><td>专设相似度智能体泛化</td><td>依赖模型临场推断</td></tr>
     ${row('q_ref_precision@8', '参考集精确率')}${row('ingredient_hit@8', '成分命中率')}${row('target_hit@8', '靶点命中率')}${row('q_validity@8', '图谱可验证率')}
     ${mas && rea ? `<tr><td>平均耗时</td><td class="num">${mas.q_latency_s}s</td><td class="num">${rea.q_latency_s}s</td></tr>` : ''}
     </table></div>`;
}

// ------------------------------------------------------------------ 入口
export async function initArchitecture(meta, demos, playDemo) {
  arch = { ...(meta.architecture || {}), _model: meta.model };
  svg = document.getElementById('arch-svg');
  draw();
  sideDefault();
  bus.on(onEvent);
  const sel = document.getElementById('arch-demo-select');
  sel.innerHTML = demos.map((d) => `<option value="${d.id}">${esc(d.title)}</option>`).join('');
  document.getElementById('arch-play').addEventListener('click', () => sel.value && playDemo(sel.value));
  renderCompare();
}
