// 核心模块：API、SSE 解析、演示回放、事件总线与公共常量
export const AGENTS = {
  planner: { label: '规划智能体', short: '规划', en: 'Planner', icon: 'planner', color: '#1d1d1f' },
  similarity: { label: '相似度智能体', short: '相似度', en: 'Similarity', icon: 'similarity', color: '#3556a8' },
  generation: { label: '生成智能体', short: '生成', en: 'Generation', icon: 'generation', color: '#0e7a5f' },
  ranking: { label: '排名智能体', short: '排名', en: 'Ranking', icon: 'ranking', color: '#b26b12' },
  reflection: { label: '反思智能体', short: '反思', en: 'Reflection', icon: 'reflection', color: '#c2412d' },
  evolution: { label: '演化智能体', short: '演化', en: 'Evolution', icon: 'evolution', color: '#6e56cf' },
  meta_review: { label: '元评审智能体', short: '元评审', en: 'Meta-review', icon: 'meta_review', color: '#2b2b2e' },
  react: { label: 'ReAct 智能体', short: 'ReAct', en: 'ReAct', icon: 'react', color: '#3a3a3c' },
};
export const settings = { thinking: 'auto', engine: 'mas' };
export const RAIL = ['planner', 'similarity', 'generation', 'ranking', 'reflection', 'evolution', 'meta_review'];
export const MODE_CN = { fast: '快思考', standard: '标准', slow: '慢思考' };
export const TOOL_CAT_CN = { kg: '知识图谱', bio: '生物学', literature: '文献' };

export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const fmtInt = (n) => (n == null ? '–' : Number(n).toLocaleString('en-US'));
export const pct = (v, d = 1) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`);

export async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

/** POST /api/analyze 并逐条解析 SSE 事件。返回 AbortController。 */
export function streamAnalyze(body, onEvent, onEnd) {
  const ctrl = new AbortController();
  (async () => {
    try {
      const resp = await fetch('/api/analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ctrl.signal,
      });
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const chunk = buf.slice(0, i);
          buf = buf.slice(i + 2);
          if (chunk.startsWith('event: end')) { onEnd && onEnd(); return; }
          const line = chunk.split('\n').find((l) => l.startsWith('data: '));
          if (line) onEvent(JSON.parse(line.slice(6)));
        }
      }
      onEnd && onEnd();
    } catch (e) {
      if (e.name !== 'AbortError') { onEvent({ type: 'error', message: String(e) }); onEnd && onEnd(); }
    }
  })();
  return ctrl;
}

/** 回放录制的事件轨迹：保留真实的先后顺序，时间间隔压缩（最长 900ms / speed）。 */
export function replay(trace, onEvent, { speed = 1.6, onEnd } = {}) {
  let cancelled = false;
  let i = 0;
  const step = () => {
    if (cancelled) return;
    if (i >= trace.length) { onEnd && onEnd(); return; }
    const ev = trace[i++];
    onEvent(ev);
    const next = trace[i];
    let gap = next ? Math.max(0, (next.t - ev.t) * 1000) : 0;
    if (next && next.type === 'tool_result' && ev.type === 'tool_call') gap = Math.min(gap, 120);
    gap = Math.min(gap, 900) / speed;
    if (next && next.type === 'thought') gap = Math.max(gap, 260 / speed);
    if (next && next.type === 'agent_start') gap = Math.max(gap, 420 / speed);
    setTimeout(step, gap);
  };
  step();
  return { cancel: () => { cancelled = true; } };
}

/** 全局运行事件总线：工作台与架构页同时订阅，实现实时联动。 */
const listeners = new Set();
export const bus = {
  on(fn) { listeners.add(fn); return () => listeners.delete(fn); },
  emit(ev) { listeners.forEach((fn) => { try { fn(ev); } catch (e) { console.error(e); } }); },
};

export function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('on');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('on'), 2400);
}

export const ENT_COLORS = { drug: '#0e7a5f', herb: '#2c9a74', ingredient: '#3556a8', target: '#b26b12', disease: '#c2412d' };
