import { h } from "./util.js";

const SVG = "http://www.w3.org/2000/svg";
function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

/** Up to about `count` round numbers between a and b. */
function ticks(a, b, count) {
  const raw = (b - a) / count, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(k => k * base).find(k => k >= raw), out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Math.round(v / step) * step);
  return out;
}
const short = v => String(Math.round(v * 100) / 100);

function tooltip(box) {
  const tip = h("div", { class: "tip", hidden: true });
  box.append(tip);
  return {
    show(x, y, ...content) {
      tip.replaceChildren(...content);
      tip.hidden = false;
      tip.style.left = Math.min(Math.max(0, x - tip.offsetWidth / 2), box.clientWidth - tip.offsetWidth) + "px";
      tip.style.top = Math.max(0, y - tip.offsetHeight - 12) + "px";
    },
    hide() { tip.hidden = true; },
  };
}

/** Redraw when the box gets a size or changes it. */
const watch = (box, draw) => {
  let width = 0;
  new ResizeObserver(() => { if (box.clientWidth && box.clientWidth !== width) { width = box.clientWidth; draw(width); } }).observe(box);
};

/**
 * Lines over seconds. series: [{name, color, points: [[x, y]]}], marks: [{x, label}].
 * Returns the element, and cursor(x) to follow a video.
 */
export function lineChart({ label, unit, series, marks = [], onSeek }) {
  const box = h("div", { class: "chart" }), H = 190, M = { l: 34, r: 12, t: 22, b: 24 };
  const tip = tooltip(box);
  const xs = series.flatMap(q => q.points.map(p => p[0])), top = Math.max(...series.flatMap(q => q.points.map(p => p[1])), .1) * 1.05;
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let now = null, cursorLine, X = () => 0;
  function draw(W) {
    X = v => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r);
    const Y = v => H - M.b - v / top * (H - M.t - M.b), back = v => x0 + (v - M.l) / (W - M.l - M.r) * (x1 - x0);
    const svg = s("svg", { width: W, height: H, role: "img", "aria-label": label });
    for (const v of ticks(0, top, 4)) {
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), class: "grid" }), s("text", { x: M.l - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, short(v)));
    }
    for (const v of ticks(x0, x1, W / 90)) svg.append(s("text", { x: X(v), y: H - 6, class: "tick", "text-anchor": "middle" }, short(v) + " s"));
    let end = -Infinity;
    for (const m of marks) {
      svg.append(s("line", { x1: X(m.x), x2: X(m.x), y1: M.t, y2: H - M.b, class: "mark" }));
      if (X(m.x) - end < 8) continue; // the name wouldn't fit; the pictures below name every moment
      const t = s("text", { x: X(m.x) + 4, y: 13, class: "tick" }, m.label);
      svg.append(t);
      end = X(m.x) + 4 + m.label.length * 6.6;
    }
    for (const q of series) svg.append(s("path", { d: "M" + q.points.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("L"), stroke: q.color, class: "line" }));
    cursorLine = s("line", { y1: M.t, y2: H - M.b, class: "cursor" });
    const hover = s("line", { y1: M.t, y2: H - M.b, class: "mark", visibility: "hidden" });
    svg.append(cursorLine, hover);
    svg.onpointermove = e => {
      const t = Math.min(x1, Math.max(x0, back(e.clientX - svg.getBoundingClientRect().left)));
      hover.setAttribute("x1", X(t)); hover.setAttribute("x2", X(t)); hover.setAttribute("visibility", "visible");
      const rows = series.map(q => {
        const p = q.points.reduce((a, b) => Math.abs(a[0] - t) <= Math.abs(b[0] - t) ? a : b);
        return h("div", {}, h("span", { class: "stroke", style: `background:${q.color}` }), h("b", {}, p[1].toFixed(1)), ` ${unit}${series.length > 1 ? " " + q.name : ""}`);
      });
      tip.show(X(t), M.t + 40, h("div", { class: "soft" }, t.toFixed(2) + " s"), ...rows);
      if (e.buttons && onSeek) onSeek(t);
    };
    svg.onpointerleave = () => { tip.hide(); hover.setAttribute("visibility", "hidden"); };
    if (onSeek) svg.onpointerdown = e => { svg.setPointerCapture(e.pointerId); onSeek(back(e.clientX - svg.getBoundingClientRect().left)); };
    box.querySelector("svg")?.remove();
    box.prepend(svg);
    if (now !== null) cursor(now);
  }
  function cursor(x) {
    now = Math.min(x1, Math.max(x0, x));
    if (cursorLine) for (const k of ["x1", "x2"]) cursorLine.setAttribute(k, X(now));
  }
  watch(box, draw);
  return { el: box, cursor };
}

const day = d => new Date(d + "T00:00").toLocaleDateString(undefined, { day: "numeric", month: "short", year: "2-digit" });
export const middle = v => { const q = [...v].sort((a, b) => a - b), n = q.length; return n % 2 ? q[(n - 1) / 2] : (q[n / 2 - 1] + q[n / 2]) / 2; };

/** Every swing as a dot, a line through each day's middle value, and the expert range behind them. */
export function historyChart({ label, unit, low, high, points, open }) {
  const box = h("div", { class: "chart" }), H = 150, M = { l: 38, r: 14, t: 8, b: 22 }, color = "#2a78d6";
  const tip = tooltip(box), known = low !== null;
  const values = points.map(p => p.value).concat(known ? [low, high] : []);
  const pad = (Math.max(...values) - Math.min(...values) || Math.abs(values[0]) || 1) * .12;
  const y0 = Math.min(...values) - pad, y1 = Math.max(...values) + pad;
  const days = [...new Set(points.map(p => p.date))].sort(), time = d => new Date(d + "T00:00").getTime();
  const t0 = time(days[0]), t1 = time(days.at(-1));
  const text = p => unit === "°" ? `${p.value.toFixed(0)}°` : `${p.value.toFixed(2)} ${unit}`;
  function draw(W) {
    const X = d => t1 === t0 ? (M.l + W - M.r) / 2 : M.l + 8 + (time(d) - t0) / (t1 - t0) * (W - M.l - M.r - 16);
    const Y = v => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    const svg = s("svg", { width: W, height: H, role: "group", "aria-label": label });
    if (known) svg.append(s("rect", { x: M.l, width: W - M.l - M.r, y: Y(high), height: Math.max(1, Y(low) - Y(high)), class: "range" }));
    for (const v of ticks(y0, y1, 3)) svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), class: "grid" }), s("text", { x: M.l - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, short(v)));
    svg.append(s("text", { x: X(days[0]), y: H - 5, class: "tick", "text-anchor": days.length > 1 ? "start" : "middle" }, day(days[0])));
    if (days.length > 1) svg.append(s("text", { x: X(days.at(-1)), y: H - 5, class: "tick", "text-anchor": "end" }, day(days.at(-1))));
    if (days.length > 1) svg.append(s("path", { d: "M" + days.map(d => `${X(d)},${Y(middle(points.filter(p => p.date === d).map(p => p.value)))}`).join("L"), stroke: color, class: "line" }));
    for (const p of points) {
      const dot = s("circle", { cx: X(p.date), cy: Y(p.value), r: 4.5, fill: color, class: "dot" });
      const hit = s("circle", { cx: X(p.date), cy: Y(p.value), r: 12, fill: "transparent", tabindex: 0, role: "link", "aria-label": `${day(p.date)}: ${text(p)}. Open this swing.`, class: "hit" });
      const show = () => { dot.setAttribute("r", 6); tip.show(X(p.date), Y(p.value), h("b", {}, text(p)), h("div", { class: "soft" }, day(p.date))); };
      const hideTip = () => { dot.setAttribute("r", 4.5); tip.hide(); };
      hit.onpointerenter = hit.onfocus = show;
      hit.onpointerleave = hit.onblur = hideTip;
      hit.onclick = () => open(p.id);
      hit.onkeydown = e => { if (e.key === "Enter") open(p.id); };
      svg.append(dot, hit);
    }
    box.querySelector("svg")?.remove();
    box.prepend(svg);
  }
  watch(box, draw);
  return box;
}
