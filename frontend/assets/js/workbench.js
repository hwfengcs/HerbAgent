// 分析工作台：输入 → 实时协作轨迹（左） + 成果画布（右）
import { AGENTS, ENT_COLORS, MODE_CN, RAIL, bus, esc, fmtInt, getJSON, replay, settings, streamAnalyze, toast } from './core.js';
import { hydrateIcons, icon } from './icons.js';

const $ = (id) => document.getElementById(id);
const S = { ctrl: null, replayCtl: null, stage: null, stages: {}, result: null, engine: 'mas', charts: {}, reactStep: 0 };

// ------------------------------------------------------------------ 初始化
export function initWorkbench(meta) {
  const k = meta.kg;
  $('hero-stats').innerHTML = [['药材', k.herbs], ['活性成分', k.ingredients], ['靶点', k.targets], ['疾病', k.diseases],
    ['图谱关系', k.herb_ingredient + k.ingredient_target + k.target_disease]]
    .map(([l, v]) => `<div class="stat"><div class="num">${fmtInt(v)}</div><div class="lab">${l}</div></div>`).join('');
  $('ask-form').addEventListener('submit', (e) => { e.preventDefault(); const q = $('ask-input').value.trim(); if (q) runQuery(q); });
  $('example-chips').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) runQuery(b.dataset.q); });
  $('new-btn').addEventListener('click', () => { stopAll(); showHero(); });
  $('result-tabs').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) switchTab(b.dataset.tab); });
  setupSuggest();
  bus.on(onEvent);
}

function setupSuggest() {
  const input = $('ask-input'), box = $('ask-suggest');
  let t;
  const TYPE = { formula: ['方剂', 'jade'], herb: ['药材', 'jade'], ingredient: ['成分', 'indigo'], target: ['靶点', ''], disease: ['疾病', 'red'] };
  input.addEventListener('input', () => {
    clearTimeout(t);
    const q = input.value.trim();
    if (!q || q.length > 12 || /[？?，,]/.test(q)) { box.classList.remove('on'); return; }
    t = setTimeout(async () => {
      const { results } = await getJSON(`/api/search?q=${encodeURIComponent(q)}&k=6`);
      const rows = results.filter((r) => ['formula', 'herb', 'ingredient'].includes(r.type));
      if (!rows.length) { box.classList.remove('on'); return; }
      box.innerHTML = rows.map((r) => `<div class="sug" data-n="${esc(r.name)}"><span>${esc(r.name)}</span>
        <span class="t tag ${TYPE[r.type][1]}">${TYPE[r.type][0]}</span></div>`).join('');
      box.classList.add('on');
    }, 180);
  });
  box.addEventListener('mousedown', (e) => {
    const s = e.target.closest('.sug');
    if (s) { input.value = `${s.dataset.n}的作用机制是什么？`; box.classList.remove('on'); }
  });
  input.addEventListener('blur', () => setTimeout(() => box.classList.remove('on'), 150));
}

// ------------------------------------------------------------------ 运行与回放
function stopAll() {
  S.ctrl?.abort(); S.ctrl = null;
  S.replayCtl?.cancel(); S.replayCtl = null;
}

export function runQuery(q) {
  stopAll();
  location.hash = '#/workbench';
  S.engine = settings.engine;
  prepareSession(q, false);
  S.ctrl = streamAnalyze({ query: q, thinking: settings.thinking, engine: settings.engine }, (ev) => bus.emit(ev),
    () => { S.ctrl = null; });
}

export async function runDemo(id, { navigate = true } = {}) {
  stopAll();
  const demo = await getJSON(`/api/demos/${id}`);
  if (navigate) location.hash = '#/workbench';
  S.engine = demo.engine || 'mas';
  prepareSession(demo.query, true);
  const trace = demo.trace || [];
  const hasFinal = trace.some((e) => e.type === 'final');
  S.replayCtl = replay(trace, (ev) => bus.emit(ev), {
    speed: 1.15, onEnd: () => { if (!hasFinal) bus.emit({ type: 'final', result: demo }); },
  });
  return demo;
}

function showHero() {
  $('hero').classList.remove('hidden');
  $('session').classList.add('hidden');
}

function prepareSession(q, isReplay) {
  $('hero').classList.add('hidden');
  $('session').classList.remove('hidden');
  $('q-text').textContent = q;
  $('replay-badge').classList.toggle('hidden', !isReplay);
  $('trace').innerHTML = '';
  $('trace-meta').textContent = '';
  $('drug-card').classList.add('hidden');
  $('live-board').innerHTML = '<div class="live-empty">智能体正在规划与检索……候选通路生成后将在此实时排序</div>';
  ['summary-box', 'path-cards', 'process', 'run-stats', 'sankey-legend'].forEach((id) => { $(id).innerHTML = ''; });
  Object.values(S.charts).forEach((c) => c.dispose());
  S.charts = {};
  S.stage = null; S.stages = {}; S.result = null; S.reactStep = 0;
  renderRail();
  switchTab('live');
}

// ------------------------------------------------------------------ 事件处理
function onEvent(ev) {
  switch (ev.type) {
    case 'run_start': if (ev.system === 'react') { S.engine = 'react'; renderRail(); } break;
    case 'agent_start': newStage(ev.agent, ev.title); break;
    case 'agent_end': endStage(ev.agent, ev.latency); break;
    case 'thought': addThought(ev); break;
    case 'tool_call': addCall(ev); break;
    case 'tool_result': resolveCall(ev); break;
    case 'llm_call': addLLM(ev); break;
    case 'llm_result': resolveLLM(ev); break;
    case 'plan': renderPlan(ev); break;
    case 'hypotheses': renderLive(ev); break;
    case 'review': renderReview(ev); break;
    case 'evolution': renderEvolutionEv(ev); break;
    case 'final': renderFinal(ev.result); break;
    case 'error': errorChip(ev); break;
    default: break;
  }
}

function stageFor(agent) {
  if (agent === 'react' && !S.stages[S.stage]) newStage('react', '推理-行动循环');
  return S.stages[S.stage];
}

function newStage(agent, title) {
  if (S.stage && S.stages[S.stage] && !S.stages[S.stage].done) endStage(S.stages[S.stage].agent);
  const meta = AGENTS[agent] || AGENTS.planner;
  const id = `st${Object.keys(S.stages).length}`;
  const el = document.createElement('div');
  el.className = 'stage active';
  el.innerHTML = `<div class="stage-head">
      <div class="avatar" style="background:${meta.color}">${icon(meta.icon)}</div>
      <div><div class="stage-name">${meta.label}</div><div class="stage-title">${esc(title || '')}</div></div>
      <div class="stage-status"><span class="spinner"></span></div></div>
    <div class="stage-body"><div class="calls"></div></div>`;
  $('trace').appendChild(el);
  S.stages[id] = { id, agent, el, calls: {}, llm: [], t0: performance.now(), done: false };
  S.stage = id;
  railState(agent, 'active');
  el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function endStage(agent, latency) {
  const st = S.stages[S.stage];
  if (!st || st.done) return;
  st.done = true;
  st.el.classList.remove('active');
  const sec = latency ?? (performance.now() - st.t0) / 1000;
  st.el.querySelector('.stage-status').innerHTML = `${icon('check').replace('<svg', '<svg class="check"')}${sec.toFixed(1)}s`;
  railState(st.agent, 'done');
}

function body(st) { return st.el.querySelector('.stage-body'); }

function addThought(ev) {
  const st = stageFor(ev.agent);
  if (!st) return;
  const d = document.createElement('div');
  d.className = 'thought';
  d.textContent = ev.text;
  body(st).insertBefore(d, st.el.querySelector('.calls'));
}

const CALL_ICON = { kg: 'kg', bio: 'bio', literature: 'literature' };
function addCall(ev) {
  const st = stageFor(ev.agent);
  if (!st) return;
  let c = st.calls[ev.tool];
  if (!c) {
    const el = document.createElement('span');
    el.className = `call ${ev.category} pending`;
    st.el.querySelector('.calls').appendChild(el);
    c = st.calls[ev.tool] = { el, n: 0, pending: 0, lat: 0, label: ev.label, cat: ev.category };
  }
  c.n += 1; c.pending += 1;
  drawCall(c);
}
function resolveCall(ev) {
  const st = stageFor(ev.agent);
  const c = st?.calls[ev.tool];
  if (!c) return;
  c.pending = Math.max(0, c.pending - 1);
  c.lat += ev.latency || 0;
  if (!ev.ok) c.el.classList.add('err');
  drawCall(c);
}
function drawCall(c) {
  c.el.classList.toggle('pending', c.pending > 0);
  c.el.innerHTML = `${icon(CALL_ICON[c.cat] || 'kg')}${esc(c.label)}${c.n > 1 ? ` <span class="n">×${c.n}</span>` : ''}` +
    (c.pending ? '' : ` <span class="n">${c.lat < 1 ? Math.round(c.lat * 1000) + 'ms' : c.lat.toFixed(1) + 's'}</span>`);
}

function addLLM(ev) {
  if (ev.agent === 'react') { S.reactStep += 1; newStage('react', `第 ${S.reactStep} 步 · 思考与行动`); }
  const st = stageFor(ev.agent);
  if (!st) return;
  const el = document.createElement('span');
  el.className = 'call llm pending';
  el.innerHTML = `${icon('llm')}<span class="mode ${ev.mode}">${MODE_CN[ev.mode] || ev.mode}</span>${esc(ev.purpose || 'LLM')}`;
  st.el.querySelector('.calls').appendChild(el);
  st.llm.push(el);
}
function resolveLLM(ev) {
  const st = stageFor(ev.agent);
  const el = st?.llm.find((x) => x.classList.contains('pending'));
  if (!el) return;
  el.classList.remove('pending');
  if (!ev.ok) el.classList.add('err');
  const tok = (ev.prompt_tokens || 0) + (ev.completion_tokens || 0);
  el.insertAdjacentHTML('beforeend', ` <span class="n">${ev.latency}s · ${fmtInt(tok)} tok</span>`);
}

function errorChip(ev) {
  const st = S.stages[S.stage];
  if (st) st.el.querySelector('.calls').insertAdjacentHTML('beforeend', `<span class="call err">${icon('alert')}${esc(ev.message)}</span>`);
  else toast(ev.message);
}

// ------------------------------------------------------------------ 进度条（智能体轨道）
function renderRail() {
  const ids = S.engine === 'react' ? ['react'] : RAIL;
  $('rail').innerHTML = ids.map((a, i) => `${i ? '<div class="rail-link" data-l="' + a + '"></div>' : ''}
    <div class="rail-node" data-a="${a}"><div class="rail-dot">${icon(AGENTS[a].icon)}</div><div class="rail-label">${AGENTS[a].short}</div></div>`).join('');
}
function railState(agent, state) {
  document.querySelectorAll('.rail-node').forEach((n) => { if (state === 'active') n.classList.remove('active'); });
  const n = document.querySelector(`.rail-node[data-a="${agent}"]`);
  if (!n) return;
  n.classList.remove('active');
  n.classList.add(state);
  if (state === 'done') {
    const l = document.querySelector(`.rail-link[data-l="${agent}"]`);
    l && l.classList.add('done');
  }
}

// ------------------------------------------------------------------ 规划 / 药物卡片
function renderPlan(ev) {
  const st = S.stages[S.stage];
  if (st) {
    st.el.querySelector('.calls').insertAdjacentHTML('beforebegin',
      `<div class="plan-steps">${ev.steps.map((s) => `<span>${AGENTS[s.agent]?.short || s.agent}·${esc(s.goal.slice(0, 10))}</span>`).join('')}</div>`);
  }
  drugCard(ev.drug, ev.thinking_mode);
}

function drugCard(d, mode) {
  if (!d) return;
  const el = $('drug-card');
  const ph = `<div class="drug-img ph">${esc((d.name || d.mention || '药')[0])}</div>`;
  const img = d.pinyin ? `<img class="drug-img" src="/assets/herbs/${d.pinyin}.jpg" alt=""/>` : ph;
  const typeCN = { formula: '方剂 / 中成药', herb: '单味药材', ingredient: '单体成分' }[d.type] || '待推断';
  const comps = (d.components || []).map((c) => `<span class="comp">${c.role ? `<b>${esc(c.role)}</b>` : ''}${esc(c.herb)}</span>`).join('');
  const eff = Array.isArray(d.efficacy) ? d.efficacy.join('、') : (d.efficacy || '');
  el.innerHTML = `${img}<div style="min-width:0">
      <div class="drug-name">${esc(d.name || d.mention)}</div>
      <div class="drug-tags"><span class="tag">${typeCN}</span>
        ${d.category ? `<span class="tag jade">${esc(d.category)}</span>` : ''}
        ${d.seen ? '<span class="tag jade">图谱已收录</span>' : '<span class="tag red">图谱未收录 · 泛化推断</span>'}
        ${mode ? `<span class="tag indigo">${MODE_CN[mode] || mode}</span>` : ''}</div>
      ${eff ? `<div class="drug-eff">功效：${esc(eff)}</div>` : ''}
      ${comps ? `<div class="comp-list">${comps}</div>` : ''}</div>`;
  const im = el.querySelector('img.drug-img');
  if (im) im.onerror = () => { im.outerHTML = ph; };
  el.classList.remove('hidden');
}

// ------------------------------------------------------------------ 实时假设池
const STAGE_CN = { generated: '生成智能体 · 候选假设', initial: '排名智能体 · 初排', final: '排名智能体 · 证据融合终排' };
function renderLive(ev) {
  const items = ev.items || [];
  if (!items.length) return;
  const max = Math.max(...items.map((x) => x.score)), min = Math.min(...items.map((x) => x.score));
  $('live-board').innerHTML = `<div class="lb-head"><span>${STAGE_CN[ev.stage] || ''}</span><span>候选总数 ${ev.total}</span></div>` +
    items.slice(0, 10).map((h, i) => {
      const w = max === min ? 100 : 18 + 82 * (h.score - min) / (max - min);
      const badge = h.origin === 'evolution' ? '<span class="badge evolution">演化</span>'
        : (h.verdict && h.verdict !== 'reserve' ? `<span class="badge ${h.verdict}">${{ keep: '保留', revise: '修订', pending: '待审' }[h.verdict] || ''}</span>` : '');
      return `<div class="lb-row" style="animation:rise .4s ${i * 0.03}s both">
        <div class="lb-rank">${i + 1}</div>
        <div class="lb-path"><span class="ent ingredient">${esc(h.ingredient)}</span><span class="arrow">→</span>
          <span class="ent target">${esc(h.target)}</span><span class="arrow">→</span><span class="ent disease">${esc(h.disease)}</span> ${badge}</div>
        <div class="lb-bar"><span style="width:${w}%"></span></div><div class="lb-score">${Number(h.score).toFixed(2)}</div></div>`;
    }).join('');
}

function renderReview(ev) {
  const st = S.stages[S.stage];
  if (!st) return;
  const c = ev.counts || {};
  st.el.querySelector('.calls').insertAdjacentHTML('beforebegin', `<div class="verdicts">
    <span class="verdict keep">保留 ${c.keep || 0}</span><span class="verdict revise">修订 ${c.revise || 0}</span>
    <span class="verdict reject">拒绝 ${c.reject || 0}</span></div>`);
}
function renderEvolutionEv() { /* 演化细节在“推理过程”页签展示 */ }

// ------------------------------------------------------------------ 最终结果
function nm(x) { return x && typeof x === 'object' ? (x.symbol || x.name) : (x || ''); }

function renderFinal(r) {
  if (!r) return;
  S.result = r;
  endStage();
  document.querySelectorAll('.rail-node').forEach((n) => n.classList.remove('active'));
  if (r.drug) drugCard(r.drug, r.thinking_mode);
  const a = r.answer || {};
  const confCN = { high: '高置信度', medium: '中等置信度', low: '低置信度' }[a.confidence] || '';
  $('summary-box').innerHTML = `${confCN ? `<div class="conf"><span class="tag ${a.confidence === 'high' ? 'jade' : a.confidence === 'low' ? 'red' : 'indigo'}">${confCN}</span>
    <span class="muted">${esc(a.confidence_reason || '')}</span></div>` : ''}<div>${esc(a.summary || '')}</div>
    ${a.limitations ? `<div class="muted" style="font-size:12.5px;margin-top:8px">局限：${esc(a.limitations)}</div>` : ''}`;
  renderPathCards(a.paths || []);
  renderProcess(r);
  renderStats(r);
  $('trace-meta').textContent = r.latency_s ? `${r.latency_s}s` : '';
  switchTab('paths');
}

function renderPathCards(paths) {
  $('path-cards').innerHTML = paths.map((p, i) => {
    const sp = p.support || {};
    const ev = p.evidence || {};
    const papers = [...(sp.papers_it || []).slice(0, 1), ...(sp.papers_ty || []).slice(0, 1)].filter((x) => x && x.title);
    const via = p.via_herb && p.via_herb !== p.drug ? `<span class="ent herb">${esc(p.via_herb)}</span><span class="arrow">→</span>` : '';
    return `<div class="pcard" style="animation-delay:${i * 0.04}s"><div class="pc-rank">${i + 1}</div><div>
      <div class="pc-chain"><span class="ent drug">${esc(p.drug || '')}</span><span class="arrow">→</span>${via}
        <span class="ent ingredient">${esc(nm(p.ingredient))}</span><span class="arrow">→</span>
        <span class="ent target">${esc(nm(p.target))}</span><span class="arrow">→</span>
        <span class="ent disease">${esc(nm(p.disease))}</span>
        ${p.origin === 'evolution' ? '<span class="badge evolution">演化产生</span>' : ''}</div>
      <div class="pc-ev">
        ${ev.chain ? `<span class="ev-chip">证据链 <b>${esc(ev.chain)}</b></span>` : ''}
        ${ev.td_source ? `<span class="ev-chip">靶点-疾病 <b>${esc(ev.td_source.replace('TCMSP_original', 'TCMSP'))}</b></span>` : ''}
        ${sp.lit_it != null ? `<span class="ev-chip">成分-靶点文献 <b>${fmtInt(sp.lit_it)}</b></span>` : ''}
        ${sp.lit_ty != null ? `<span class="ev-chip">靶点-疾病文献 <b>${fmtInt(sp.lit_ty)}</b></span>` : ''}
        ${sp.ppi_degree ? `<span class="ev-chip">PPI 度 <b>${sp.ppi_degree}</b></span>` : ''}
        ${(sp.kegg || []).slice(0, 2).map((k) => `<span class="ev-chip">KEGG <b>${esc(k)}</b></span>`).join('')}
      </div>
      <div class="pc-exp">${esc(p.explanation || '')}</div>
      ${papers.length ? `<div class="pc-more">代表文献：${papers.map((x) => x.pmid ? `<a href="https://pubmed.ncbi.nlm.nih.gov/${x.pmid}/" target="_blank">${esc(x.title)}</a>` : esc(x.title)).join('；')}</div>` : ''}
      ${(p.history || []).length ? `<div class="pc-hist">${esc(p.history[p.history.length - 1])}</div>` : ''}
    </div></div>`;
  }).join('') || '<div class="empty">暂无结果</div>';
}

function renderStats(r) {
  const u = r.usage || {};
  const tools = Object.values(r.tool_stats || {}).reduce((a, b) => a + b, 0);
  $('run-stats').innerHTML = [['总耗时', `${r.latency_s ?? '–'}s`], ['LLM 调用', u.calls], ['输入 tokens', fmtInt(u.prompt_tokens)],
    ['输出 tokens', fmtInt(u.completion_tokens)], ['其中推理', fmtInt(u.reasoning_tokens)], ['工具调用', tools],
    ['候选通路', fmtInt(r.n_candidates)], ['估算费用', u.cost_usd != null ? `$${u.cost_usd.toFixed(4)}` : '–']]
    .map(([k, v]) => `<span>${k}<b>${v ?? '–'}</b></span>`).join('');
}

function renderProcess(r) {
  const reviews = r.reviews || [];
  const evo = r.evolution_log || [];
  const g = r.generalization || {};
  const prior = r.prior || {};
  const nFinal = (r.answer?.paths || []).length;
  const funnel = [['候选通路', r.n_candidates || 0], ['候选假设', 30], ['进入审稿', reviews.reduce((a, x) => a + (x.items?.length || 0), 0)],
    ['演化变更', evo.length], ['最终通路', nFinal]];
  const mx = Math.max(...funnel.map((x) => Math.log10(x[1] + 1)));
  const VCN = { keep: '保留', revise: '修订', reject: '拒绝' };
  const ECN = { mutate: '定向替换', reject: '移除', promote: '补位', retain: '保留原假设' };
  let html = `<div class="proc-card"><h4>${icon('chart')}推理漏斗</h4><div class="funnel">${funnel.map(([l, v]) =>
    `<div class="funnel-col"><b>${fmtInt(v)}</b><div class="funnel-bar" style="height:${8 + 80 * Math.log10(v + 1) / (mx || 1)}px"></div><span>${l}</span></div>`).join('')}</div></div>`;
  if (g.drug_type) {
    const comps = (g.components || []).map((c) => `<span class="comp"><b>${esc(c.role || '')}</b>${esc(c.herb)}${c.linked ? ` → ${esc(c.linked)}` : ' ✕'}</span>`).join('');
    const cons = [...(g.constituents || []), ...(g.analogs || [])].slice(0, 16).map((c) => `<span class="comp">${esc(c.query)} → ${esc(c.linked)}${c.similarity ? ` (${c.similarity})` : ''}</span>`).join('');
    html += `<div class="proc-card"><h4>${icon('similarity')}相似度智能体 · 泛化推断</h4>
      <div class="muted" style="font-size:12.5px">${esc(g.efficacy || '')}</div>
      ${comps ? `<div class="comp-list" style="margin-top:8px">${comps}</div>` : ''}${cons ? `<div class="comp-list" style="margin-top:8px">${cons}</div>` : ''}
      ${(g.similar_herbs || []).length ? `<div class="muted" style="font-size:12.5px;margin-top:8px">借鉴亲缘药材：${esc(g.similar_herbs.join('、'))}</div>` : ''}</div>`;
  }
  if (prior.rationale) {
    html += `<div class="proc-card"><h4>${icon('generation')}生成智能体 · 知识先验</h4>
      <div class="comp-list">${(prior.key_ingredients || []).map((x) => `<span class="ent ingredient">${esc(x.name)}</span>`).join('')}</div>
      <div class="comp-list" style="margin-top:6px">${(prior.disease_systems || []).map((x) => `<span class="ent disease">${esc(x)}</span>`).join('')}</div>
      <div class="muted" style="font-size:12.5px;margin-top:8px">${esc(prior.rationale)}</div></div>`;
  }
  reviews.forEach((rv) => {
    html += `<div class="proc-card"><h4>${icon('reflection')}反思智能体 · 第 ${rv.round || 1} 轮审稿
      <span class="verdicts" style="margin-left:auto">${['keep', 'revise', 'reject'].map((k) => `<span class="verdict ${k}">${VCN[k]} ${rv.counts?.[k] || 0}</span>`).join('')}</span></h4>
      <div class="muted" style="font-size:12.5px;margin-bottom:10px">${esc(rv.overall || '')}</div>
      <div class="proc-list">${(rv.items || []).map((it) => `<div class="proc-item"><span class="verdict ${it.verdict}">${VCN[it.verdict]}</span>
        <div><div>${esc(it.path)}</div><div class="crit">${esc(it.critique || '')}</div></div></div>`).join('')}</div></div>`;
  });
  if (evo.length) {
    html += `<div class="proc-card"><h4>${icon('evolution')}演化智能体 · 变异与选择</h4><div class="proc-list">${evo.map((e) =>
      `<div class="proc-item"><span class="badge ${e.type === 'reject' ? 'revise' : 'evolution'}">${ECN[e.type] || e.type}</span>
        <div>${esc(e.label || '')}${e.old ? `<div class="crit">${esc(e.old)} → ${esc(e.new)}</div>` : ''}${e.reason ? `<div class="crit">${esc(e.reason)}</div>` : ''}</div></div>`).join('')}</div></div>`;
  }
  $('process').innerHTML = html;
}

// ------------------------------------------------------------------ 图表（在页签可见时渲染）
function switchTab(tab) {
  document.querySelectorAll('#result-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
  document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('on', p.dataset.pane === tab));
  if (!S.result) return;
  requestAnimationFrame(() => {
    if (tab === 'paths') drawSankey(S.result);
    if (tab === 'bio') { drawKegg(S.result); drawPPI(S.result); }
  });
}

function chart(id) {
  if (S.charts[id]) { S.charts[id].resize(); return S.charts[id]; }
  S.charts[id] = echarts.init($(id), null, { renderer: 'svg' });
  return S.charts[id];
}
window.addEventListener('resize', () => Object.values(S.charts).forEach((c) => c.resize()));

function drawSankey(r) {
  const paths = r.answer?.paths || [];
  const nodes = new Map(), links = new Map();
  const add = (type, name) => { const k = `${type}|${name}`; if (!nodes.has(k)) nodes.set(k, { name: k, itemStyle: { color: ENT_COLORS[type] } }); return k; };
  const link = (a, b) => { const k = `${a}>>${b}`; links.set(k, (links.get(k) || 0) + 1); };
  paths.forEach((p) => {
    const d = add('drug', p.drug || r.drug?.name || '药物');
    let prev = d;
    if (p.via_herb && p.via_herb !== p.drug) { const h = add('herb', p.via_herb); link(d, h); prev = h; }
    const i = add('ingredient', nm(p.ingredient)), t = add('target', nm(p.target)), y = add('disease', nm(p.disease));
    link(prev, i); link(i, t); link(t, y);
  });
  const ch = chart('sankey');
  ch.setOption({
    animationDuration: 900,
    tooltip: { trigger: 'item', formatter: (x) => (x.dataType === 'edge' ? `${x.data.source.split('|')[1]} → ${x.data.target.split('|')[1]}` : x.name.split('|')[1]) },
    series: [{
      type: 'sankey', left: 8, right: 120, top: 10, bottom: 10, nodeGap: 12, nodeWidth: 12, layoutIterations: 64, draggable: true,
      emphasis: { focus: 'adjacency' },
      data: [...nodes.values()],
      links: [...links.entries()].map(([k, v]) => { const [s, t] = k.split('>>'); return { source: s, target: t, value: v }; }),
      label: { formatter: (x) => x.name.split('|')[1], fontSize: 12.5, color: '#3a3a3c', fontFamily: 'Geist, PingFang SC, Microsoft YaHei' },
      lineStyle: { color: 'gradient', opacity: 0.28, curveness: 0.5 },
      itemStyle: { borderWidth: 0, borderRadius: 3 },
    }],
  }, true);
  $('sankey-legend').innerHTML = [['药物', 'drug'], ['组成药材', 'herb'], ['活性成分', 'ingredient'], ['靶点', 'target'], ['疾病', 'disease']]
    .map(([l, t]) => `<span><i style="background:${ENT_COLORS[t]}"></i>${l}</span>`).join('');
}

function drawKegg(r) {
  const terms = (r.bio?.kegg || []).slice(0, 10).reverse();
  const ch = chart('kegg-chart');
  if (!terms.length) { ch.clear(); return; }
  ch.setOption({
    grid: { left: 210, right: 40, top: 10, bottom: 30 },
    tooltip: { formatter: (x) => `${x.name}<br/>基因比 ${terms[x.dataIndex].gene_ratio} · padj=${terms[x.dataIndex].padj.toExponential(1)}<br/>${terms[x.dataIndex].genes.join(', ')}` },
    xAxis: { type: 'value', name: '-log10(padj)', nameLocation: 'middle', nameGap: 22, splitLine: { lineStyle: { color: '#f0f0f2' } }, axisLabel: { color: '#8e8e93' } },
    yAxis: { type: 'category', data: terms.map((t) => t.term), axisLabel: { color: '#3a3a3c', width: 196, overflow: 'truncate' }, axisLine: { show: false }, axisTick: { show: false } },
    series: [{ type: 'bar', barWidth: 12, data: terms.map((t) => +(-Math.log10(Math.max(t.padj, 1e-300))).toFixed(2)),
      itemStyle: { borderRadius: [0, 6, 6, 0], color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: '#9fd6c4' }, { offset: 1, color: '#0e7a5f' }]) },
      label: { show: true, position: 'right', color: '#8e8e93', fontSize: 11, formatter: (x) => terms[x.dataIndex].gene_ratio } }],
  }, true);
}

function drawPPI(r) {
  const edges = r.bio?.ppi_edges || [];
  const hubs = new Set((r.bio?.hubs || []).slice(0, 6).map((h) => h.gene));
  const finalT = new Set((r.answer?.paths || []).map((p) => nm(p.target)));
  const deg = {};
  edges.forEach((e) => { deg[e.a] = (deg[e.a] || 0) + 1; deg[e.b] = (deg[e.b] || 0) + 1; });
  const ch = chart('ppi-chart');
  ch.setOption({
    tooltip: { formatter: (x) => (x.dataType === 'node' ? `${x.name} · 度 ${deg[x.name]}` : `${x.data.source} — ${x.data.target}`) },
    series: [{
      type: 'graph', layout: 'force', roam: true, force: { repulsion: 140, edgeLength: [40, 110], gravity: 0.08 },
      data: Object.keys(deg).map((g) => ({ name: g, symbolSize: 8 + Math.sqrt(deg[g]) * 5,
        itemStyle: { color: hubs.has(g) ? '#0e7a5f' : finalT.has(g) ? '#b26b12' : '#c9ccd3' },
        label: { show: hubs.has(g) || finalT.has(g) || deg[g] > 6, fontSize: 11, color: '#3a3a3c' } })),
      links: edges.map((e) => ({ source: e.a, target: e.b, lineStyle: { width: 0.6 + (e.score || 0.5) * 1.2 } })),
      lineStyle: { color: '#d6d8de', opacity: 0.8 },
      emphasis: { focus: 'adjacency', lineStyle: { width: 2 } },
    }],
  }, true);
}

export function currentResult() { return S.result; }
export { hydrateIcons };
