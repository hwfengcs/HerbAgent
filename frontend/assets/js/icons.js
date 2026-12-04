// 线性图标（24×24，1.6px 描边）。用法：<i data-icon="name"></i> 或 icon('name')
const P = {
  sparkle: '<path d="M12 3l1.8 4.9L19 9.7l-5.2 1.8L12 16.5l-1.8-5L5 9.7l5.2-1.8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
  network: '<circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><path d="M10.9 6.9L6.2 16M13.1 6.9l4.7 9.1M7.2 18h9.6"/>',
  chart: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  table: '<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M3 9.5h18M3 15h18M9 9.5V20"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>',
  'arrow-up': '<path d="M12 19V5M5.5 11.5L12 5l6.5 6.5"/>',
  user: '<circle cx="12" cy="8" r="3.6"/><path d="M4.5 20c1.2-3.7 4.1-5.6 7.5-5.6s6.3 1.9 7.5 5.6"/>',
  play: '<path d="M7 4.8v14.4a.8.8 0 001.2.7l11.4-7.2a.8.8 0 000-1.4L8.2 4.1A.8.8 0 007 4.8z"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  graph: '<circle cx="6" cy="6" r="2.3"/><circle cx="18" cy="7" r="2.3"/><circle cx="12" cy="18" r="2.3"/><circle cx="19" cy="17" r="1.6"/><path d="M8.2 6.4l7.5.4M7.2 8l3.7 7.9M16.8 9l-3.7 7.1M14.2 18l3.3-.6"/>',
  book: '<path d="M4 5.5A2.5 2.5 0 016.5 3H20v15H6.5A2.5 2.5 0 004 20.5z"/><path d="M4 20.5A2.5 2.5 0 016.5 18H20v3H6.5A2.5 2.5 0 014 20.5zM9 7.5h7M9 11h5"/>',
  branch: '<circle cx="6" cy="5" r="2.2"/><circle cx="6" cy="19" r="2.2"/><circle cx="18" cy="9" r="2.2"/><path d="M6 7.2v9.6M18 11.2c0 3.5-3.2 4.3-6.5 4.6-2.6.2-4.4.8-5.5 1.8"/>',
  check: '<path d="M5 12.5l4.2 4.2L19 7"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17.2v.3"/>',
  leaf: '<path d="M5 19c0-8 5.5-13.5 15-14-.4 9.6-6 15-14 15"/><path d="M5 19l7.5-7.5"/>',
  pill: '<rect x="3" y="8.5" width="18" height="7" rx="3.5" transform="rotate(-35 12 12)"/><path d="M9.6 8.6l4.8 6.8"/>',
  molecule: '<circle cx="12" cy="12" r="2.4"/><circle cx="5" cy="6" r="1.8"/><circle cx="19" cy="6" r="1.8"/><circle cx="5" cy="18" r="1.8"/><circle cx="19" cy="18" r="1.8"/><path d="M6.4 7.2l3.8 3.2M17.6 7.2l-3.8 3.2M6.4 16.8l3.8-3.2M17.6 16.8l-3.8-3.2"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="0.8"/>',
  heart: '<path d="M12 20s-7.5-4.6-7.5-10A4.3 4.3 0 0112 7.3 4.3 4.3 0 0119.5 10c0 5.4-7.5 10-7.5 10z"/>',
  // ---- 智能体 ----
  planner: '<circle cx="12" cy="12" r="8.5"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>',
  similarity: '<circle cx="8.5" cy="12" r="5"/><circle cx="15.5" cy="12" r="5"/>',
  generation: '<path d="M4 20l9.5-9.5M15 4.5l1 2.6 2.6 1-2.6 1-1 2.6-1-2.6-2.6-1 2.6-1zM19 13l.6 1.4L21 15l-1.4.6L19 17l-.6-1.4L17 15l1.4-.6z"/>',
  ranking: '<path d="M4 20h16M6 20v-5h3.5v5M10.25 20V9h3.5v11M14.5 20v-8H18v8"/><path d="M12 3.5l.8 1.6 1.7.3-1.2 1.2.3 1.7-1.6-.8-1.6.8.3-1.7-1.2-1.2 1.7-.3z"/>',
  reflection: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.3 15.3L20 20M7.8 10.6l1.9 1.9 3.6-3.6"/>',
  evolution: '<path d="M7 3c0 5 10 5 10 10s-10 5-10 8M17 3c0 5-10 5-10 10M17 21c0-1.6-1-2.7-2.6-3.6"/><path d="M8.5 6.5h7M8.5 17.5h7"/>',
  meta_review: '<path d="M6 3.5h8.5L19 8v12.5H6z"/><path d="M14 3.5V8h5M9 12h7M9 15.5h4.5"/><circle cx="16.5" cy="17.5" r="2.6"/>',
  react: '<path d="M20 12a8 8 0 11-2.3-5.6M20 4.5v4h-4"/><path d="M9 12h6M12 9v6"/>',
  memory: '<ellipse cx="12" cy="6" rx="7" ry="2.8"/><path d="M5 6v12c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8V6M5 12c0 1.5 3.1 2.8 7 2.8s7-1.3 7-2.8"/>',
  llm: '<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2.5v2.5M15 2.5v2.5M9 19v2.5M15 19v2.5M2.5 9H5M2.5 15H5M19 9h2.5M19 15h2.5M9.5 9.5h5v5h-5z"/>',
  // ---- 工具类别 ----
  kg: '<circle cx="6" cy="6" r="2.3"/><circle cx="18" cy="7" r="2.3"/><circle cx="12" cy="18" r="2.3"/><path d="M8.2 6.4l7.5.4M7.2 8l3.7 7.9M16.8 9l-3.7 7.1"/>',
  bio: '<path d="M7 3c0 5 10 5 10 10s-10 5-10 8M17 3c0 5-10 5-10 10"/><path d="M8.5 6.5h7M8.5 17.5h7M9.5 12h5"/>',
  literature: '<path d="M4 5.5A2.5 2.5 0 016.5 3H20v15H6.5A2.5 2.5 0 004 20.5z"/><path d="M4 20.5A2.5 2.5 0 016.5 18H20v3H6.5A2.5 2.5 0 014 20.5z"/>',
  report: '<path d="M6 3.5h8.5L19 8v12.5H6z"/><path d="M14 3.5V8h5M9 12h7M9 15.5h7"/>',
};

export function icon(name) {
  const p = P[name] || P.sparkle;
  return `<svg class="ico" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${p}</svg>`;
}

export function hydrateIcons(root = document) {
  root.querySelectorAll('i[data-icon]').forEach((el) => {
    if (!el.dataset.done) { el.innerHTML = icon(el.dataset.icon); el.dataset.done = '1'; }
  });
}

export const ICON_PATHS = P;
