export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on") || (k in el && typeof v !== "string")) el[k] = v;
    else if (v !== undefined && v !== null) el.setAttribute(k, v);
  }
  el.append(...children.flat(2).filter(c => c !== null && c !== undefined && c !== false));
  return el;
}

let hide;
export function notice(text) {
  const n = document.getElementById("notice");
  n.textContent = text;
  n.hidden = false;
  clearTimeout(hide);
  hide = setTimeout(() => { n.hidden = true; }, 7000);
}

export async function api(method, path, body) {
  let r;
  try {
    r = await fetch("/api" + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body && JSON.stringify(body),
    });
  } catch {
    throw Error("The program isn't running any more. Start it again with: tmotion gui");
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(data.error ?? "Something went wrong.");
  return data;
}

/** Run an action from a button: no double clicks, and errors are shown. */
export const act = f => async e => {
  const b = e?.currentTarget;
  if (b) b.disabled = true;
  try { await f(e); } catch (err) { notice(err.message); } finally { if (b) b.disabled = false; }
};

export function clock(s) {
  s = Math.max(0, Math.floor(s));
  const m = Math.floor(s / 60) % 60, hours = Math.floor(s / 3600);
  return (hours ? hours + ":" + String(m).padStart(2, "0") : m) + ":" + String(s % 60).padStart(2, "0");
}

/** Size a canvas for the screen's sharpness. Drawing then uses CSS pixels. */
export function sharp(canvas, ratio) {
  const w = canvas.clientWidth, height = ratio ? w * ratio : canvas.clientHeight;
  const d = window.devicePixelRatio || 1;
  if (ratio) canvas.style.height = height + "px";
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(height * d)) {
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(height * d);
  }
  const c = canvas.getContext("2d");
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, height);
  return [c, w, height];
}

export const COLORS = ["#ee7d1b", "#2f86dc"];

/** `court` comes from the server. Its view is half the width and height of the map, in metres. */
export function drawCourt(c, w, court) {
  const [HALF_W, HALF_H] = court.view, s = w / (2 * HALF_W), at = ([x, y]) => [(x + HALF_W) * s, (HALF_H - y) * s];
  const line = (a, b) => { c.beginPath(); c.moveTo(...at(a)); c.lineTo(...at(b)); c.stroke(); };
  c.strokeStyle = "#fff";
  c.lineWidth = Math.max(1, s / 10);
  for (const [a, b] of court.lines) line(a, b);
  c.strokeStyle = "#b9c8c0";
  line([-court.posts, 0], [court.posts, 0]);
  return [at, s];
}

/** A calendar day such as 2026-12-23, without shifting it to another time zone. */
export const plainDate = d => new Date(d + "T00:00").toLocaleDateString(undefined, { dateStyle: "medium" });

/** A row of buttons of which one is on. */
export function choice(name, options, first, set) {
  const buttons = options.map(([text, value]) => h("button", { type: "button", "aria-pressed": String(value === first), onclick: e => {
    buttons.forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget)));
    set(value);
  } }, text));
  return h("div", { class: "choice", role: "group", "aria-label": name }, buttons);
}

/** `path` is a session or a swing. */
export function upload(path, file, progress) {
  return new Promise((ok, fail) => { // fetch can't report upload progress
    const x = new XMLHttpRequest();
    x.open("PUT", `/api${path}/video?name=${encodeURIComponent(file.name)}`);
    x.upload.onprogress = e => { if (e.lengthComputable) progress(e.loaded / e.total); };
    x.onerror = () => fail(Error("The import was interrupted."));
    x.onload = () => {
      if (x.status < 300) return ok();
      let message = "The import failed.";
      try { message = JSON.parse(x.response).error; } catch { /* keep the general message */ }
      fail(Error(message));
    };
    x.send(file);
  });
}

/** How often the program was right by itself. `where` says which rallies were compared. */
export const accuracyTable = (rows, where) => {
  const percent = v => Math.round(v * 100) + "%";
  return h("div", { class: "accuracy" }, h("h2", {}, "How accurate the program is"),
    h("p", { class: "small soft" }, `What the program found by itself, compared with what you checked: ${where}.`),
    h("div", { class: "scroll" }, h("table", { class: "stats" },
      h("thead", {}, h("tr", {}, h("td"), h("th", { scope: "col" }, "Right"), h("th", { scope: "col" }, "Likely range"))),
      h("tbody", {}, rows.map(r => h("tr", {}, h("th", { scope: "row" }, r.name),
        h("td", { class: "num" }, `${percent(r.right / r.of)} (${r.right} of ${r.of})`),
        h("td", { class: "num" }, r.range.map(percent).join(" to "))))))),
    h("p", { class: "small soft" }, "The range shows how far off the number can be with so few shots. Check more rallies to narrow it."));
};
