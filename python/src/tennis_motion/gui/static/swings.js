import { historyChart, lineChart, middle } from "./charts.js";
import { act, api, choice, h, notice, plainDate, upload } from "./util.js";

export const STROKES = { auto: "Recognize it", forehand: "Forehand", backhand: "Backhand", serve: "Serve" };
const COLORS = ["#d9680a", "#2a78d6"], ARM = "#ffc400", BODY = "#7fe08a";
const KINDS = { "one-handed backhand": "One-handed backhand", "two-handed backhand": "Two-handed backhand" };
const kindName = k => KINDS[k] ?? STROKES[k];
export const swingTitle = s => `${kindName(s.kind ?? s.found) ?? (s.stroke === "auto" ? "Swing" : STROKES[s.stroke])}, ${s.player}, ${plainDate(s.date)}`;
const added = s => "Added " + new Date(s.created).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const digits = m => m.unit === "°" ? 0 : 2;
const number = (m, v) => v === undefined || v === null ? "Unknown" : v.toFixed(digits(m));
const withUnit = (m, v) => v === undefined ? "Unknown" : number(m, v) + (m.unit === "°" ? "°" : ` ${m.unit}`);
const range = m => m.low === null ? "Unknown" : `${number(m, m.low)} to ${number(m, m.high)}`;

/** Measured with another pose model than the expert ranges, so they don't fit together. */
const outdated = (s, model) => Boolean(model.about && s.pose && s.pose !== model.about.pose);

function modelNote(model) {
  if (model.about) return null;
  return h("div", { class: "panel" }, h("p", {}, h("b", {}, "There's no trained model yet. "),
    "Swings can be measured and compared, but recognizing the stroke, expert ranges and tips need the model. The quick start in the README shows how to train it."));
}

export async function swingsView(reload) {
  const [all, model] = await Promise.all([api("GET", "/swings"), api("GET", "/model")]);
  const chosen = new Set(), players = [...new Set(all.map(s => s.player))].sort();
  const compare = h("a", { class: "button", hidden: true }, "Compare these two");
  const hint = h("p", { class: "small soft" }, "Tick two swings to compare them.");
  const list = h("ul", { class: "sessions" });
  let who = "";
  const remove = s => act(async () => {
    if (!confirm(`Delete “${swingTitle(s)}”, with its imported copy of the video and its results? Your original video file isn't touched.`)) return;
    await api("DELETE", `/swings/${s.id}`);
    await reload();
  });
  const status = { "no video": "No video", "needs analysis": "Not analysed yet", analysing: "Being analysed", ready: "" };
  const item = s => h("li", {},
    h("div", { class: "row pick" }, h("input", { type: "checkbox", "aria-label": `Compare ${swingTitle(s)}`, disabled: s.status !== "ready", checked: chosen.has(s.id), onchange: e => {
      if (e.target.checked) chosen.add(s.id); else chosen.delete(s.id);
      show();
    } }), s.status === "no video" ? h("div", { class: "thumb" }) : h("img", { class: "thumb", src: `/api/swings/${s.id}/frame`, alt: "", loading: "lazy" })),
    h("div", {}, h("h2", {}, swingTitle(s)), h("p", { class: "soft small" }, [status[s.status], added(s)].filter(Boolean).join(". "))),
    h("div", { class: "row" }, s.status === "no video" ? null : h("a", { class: "button", href: `#/swing/${s.id}` }, "Open"),
      h("button", { class: "danger", disabled: s.status === "analysing", "aria-label": `Delete ${swingTitle(s)}`, onclick: remove(s) }, "Delete")));
  function show() {
    if (chosen.size > 2) chosen.delete([...chosen][0]); // keep the last two
    list.replaceChildren(...all.filter(s => !who || s.player === who).map(item));
    compare.hidden = chosen.size !== 2;
    hint.hidden = !compare.hidden;
    compare.setAttribute("href", `#/compare/${[...chosen].join("/")}`);
  }
  show();
  const add = h("a", { class: "button main", href: "#/swings/new" }, "New swing");
  if (!all.length) {
    return { el: h("div", { class: "side" }, h("div", { class: "empty" }, h("h1", {}, "Look closely at one swing"),
      h("p", {}, "Import a short video of a single swing. You get the skeleton, the key moments and measurements that you can compare with experts and with your earlier swings."),
      h("p", { class: "soft" }, "Film from the front, with the whole body in view. Videos stay on this computer."), add), modelNote(model)) };
  }
  return { el: h("div", { class: "side" },
    h("div", { class: "top" }, h("h1", {}, "Swings"), h("div", { class: "row" }, h("a", { class: "button", href: "#/progress" }, "Progress"), add)),
    modelNote(model),
    h("div", { class: "row" }, players.length > 1 ? choice("Player", [["All", ""], ...players.map(p => [p, p])], "", v => { who = v; show(); }) : null, compare, hint),
    list) };
}

function swingFields(s, model, known = []) {
  return [
    h("div", { class: "pair" },
      h("label", {}, "Player", h("input", { name: "player", required: true, maxLength: 60, value: s.player, list: "players", autocomplete: "off" }), h("datalist", { id: "players" }, known.map(p => h("option", { value: p })))),
      h("label", {}, "Date", h("input", { name: "date", type: "date", required: true, value: s.date }))),
    h("div", { class: "pair" },
      h("label", {}, "Stroke", h("select", { name: "stroke" }, Object.entries(STROKES).filter(([k]) => model.about || k !== "auto").map(([k, v]) => h("option", { value: k, selected: k === s.stroke }, v)))),
      h("label", {}, "Racket arm", h("select", { name: "arm" }, [...(model.about ? [["auto", "Find it"]] : []), ["right", "Right"], ["left", "Left"]].map(([k, v]) => h("option", { value: k, selected: k === s.arm }, v))))),
    h("label", { class: "check" }, h("input", { type: "checkbox", name: "mirrored", checked: s.mirrored }), h("span", {}, "The video is mirrored, as selfie videos often are")),
  ];
}
const readFields = form => {
  const d = new FormData(form);
  return { player: d.get("player"), date: d.get("date"), stroke: d.get("stroke"), arm: d.get("arm"), mirrored: d.get("mirrored") !== null };
};

export async function newSwingView() {
  const [all, sessions, model] = await Promise.all([api("GET", "/swings"), api("GET", "/sessions"), api("GET", "/model")]);
  const known = [...new Set([...all.map(s => s.player), ...sessions.flatMap(s => s.players.map(p => p.name))])].sort();
  const now = new Date(), pad = v => String(v).padStart(2, "0"), last = all[0];
  const start = { player: last?.player ?? "", arm: model.about ? last?.arm ?? "auto" : last?.arm_found ?? "right", mirrored: last?.mirrored ?? false, stroke: model.about ? "auto" : "forehand",
    date: `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}` };
  const bar = h("progress", { max: 1, value: 0, "aria-label": "Import progress" }), wait = h("div", { hidden: true }, h("p", {}, "Importing the video..."), bar);
  const go = h("button", { class: "main" }, "Import and analyse");
  const form = h("form", { onsubmit: async e => {
    e.preventDefault();
    let s;
    go.disabled = true; wait.hidden = false;
    try {
      s = await api("POST", "/swings", readFields(form));
      await upload(`/swings/${s.id}`, form.elements.namedItem("file").files[0], v => { bar.value = v; });
      await api("POST", `/swings/${s.id}/analysis`);
      location.hash = `#/swing/${s.id}`;
    } catch (err) {
      if (s) await api("DELETE", `/swings/${s.id}`).catch(() => {}); // only the empty swing made above
      notice(err.message);
      go.disabled = false; wait.hidden = true;
    }
  } },
    h("label", {}, "Video", h("small", {}, "One swing, filmed from the front with the whole body in view"), h("input", { type: "file", name: "file", accept: "video/*,.mkv,.avi", required: true })),
    swingFields(start, model, known), wait,
    h("div", { class: "row" }, go, h("a", { class: "button", href: "#/swings" }, "Cancel")));
  return { el: h("div", { class: "side" }, h("h1", {}, "New swing"), modelNote(model), form) };
}

/** The video with the skeleton drawn on top. */
function player(id, A) {
  const video = h("video", { src: `/api/swings/${id}/preview.mp4`, playsInline: true, muted: true, preload: "auto" });
  const canvas = h("canvas", { width: A.size[0], height: A.size[1], "aria-hidden": "true" });
  const last = (A.pixels.length - 1) / A.fps;
  return {
    el: h("div", { class: "film", style: `--shape:${A.size[0] / A.size[1]}` }, video, canvas), video, last,
    draw(on) {
      const c = canvas.getContext("2d"), i = Math.min(A.pixels.length - 1, Math.round(video.currentTime * A.fps)), p = A.pixels[i];
      c.clearRect(0, 0, canvas.width, canvas.height);
      if (!on) return;
      const thick = Math.max(2, A.size[1] / 180), arm = new Set(A.arm);
      c.lineCap = "round";
      for (const [a, b] of A.bones) {
        const racket = arm.has(a) && arm.has(b);
        c.strokeStyle = racket ? ARM : BODY; c.lineWidth = thick * (racket ? 1.5 : 1);
        c.beginPath(); c.moveTo(...p[a]); c.lineTo(...p[b]); c.stroke();
      }
      c.strokeStyle = "#ff4d3d"; c.lineWidth = thick;
      c.beginPath();
      for (let k = Math.max(0, i - 12); k <= i; k++) c.lineTo(...A.pixels[k][A.arm[0]]);
      c.stroke();
    },
    close() { video.removeAttribute("src"); video.load(); },
  };
}

/** Play, speed, step and skeleton controls for one or two players. `at` and `seek` use shared time. */
function controls({ films, at, seek, first, last, shift, onTime }) {
  let bones = true, rate = .5, frame, playing = false;
  const play = h("button", { class: "main", style: "width:92px", onclick: () => set(!playing) }, "Play");
  const time = h("span", { class: "num" });
  function set(on) {
    if (on && at() >= last - .05) seek(first);
    playing = on;
    play.textContent = on ? "Pause" : "Play";
    for (const f of films) { f.video.playbackRate = rate; if (on) f.video.play().catch(() => {}); else f.video.pause(); }
  }
  const go = t => { set(false); seek(Math.min(last, Math.max(first, t))); };
  const loop = () => {
    const t = at();
    if (playing && t >= last - .02) set(false);
    // Videos drift apart, so pull the others back to the first one.
    if (playing) films.forEach((f, i) => { if (i && Math.abs(f.video.currentTime - shift[i] - t) > .06) f.video.currentTime = t + shift[i]; });
    films.forEach(f => f.draw(bones));
    time.textContent = `${(Math.round(t * 100) / 100 || 0).toFixed(2)} s`; // never "-0.00"
    onTime(t);
    frame = requestAnimationFrame(loop);
  };
  const keys = e => {
    if (e.target.closest?.("input, select") || (e.key === " " && e.target.closest?.("button, a, summary, [role=link]"))) return;
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (e.key === " ") { e.preventDefault(); set(!playing); }
    else if (step) { e.preventDefault(); go(at() + step / 30); }
  };
  return {
    el: h("div", { class: "row" }, play, h("button", { "aria-label": "One frame back", onclick: () => go(at() - 1 / 30) }, "- 1"),
      h("button", { "aria-label": "One frame forward", onclick: () => go(at() + 1 / 30) }, "+ 1"), time,
      choice("Speed", [["0.1x", .1], ["0.25x", .25], ["0.5x", .5], ["1x", 1]], rate, v => { rate = v; films.forEach(f => { f.video.playbackRate = v; }); }),
      h("label", { class: "check" }, h("input", { type: "checkbox", checked: true, onchange: e => { bones = e.target.checked; } }), h("span", {}, "Skeleton"))),
    go,
    start() { addEventListener("keydown", keys); loop(); },
    stop() { cancelAnimationFrame(frame); removeEventListener("keydown", keys); films.forEach(f => f.close()); },
  };
}

export async function swingView(s, reload) {
  const path = `/swings/${s.id}`;
  const [A, model, all] = await Promise.all([api("GET", path + "/results"), api("GET", "/model"), api("GET", "/swings")]);
  const film = player(s.id, A), seek = t => { film.video.currentTime = t; };
  const chart = lineChart({ label: "Speed of the racket hand over time", unit: "torso lengths/s", onSeek: t => ui.go(t),
    series: [{ name: s.player, color: COLORS[1], points: A.speed.map((v, i) => [i / A.fps, v]) }],
    marks: A.moments.map(m => ({ x: m.seconds, label: m.name })) });
  const ui = controls({ films: [film], at: () => film.video.currentTime, seek, first: 0, last: film.last, shift: [0], onTime: chart.cursor });
  const others = all.filter(o => o.id !== s.id && o.status === "ready");
  const form = h("form", { class: "small", onsubmit: act(async e => {
    e.preventDefault();
    const changed = await api("PATCH", path, readFields(form));
    if (changed.status !== "ready") await api("POST", path + "/analysis");
    reload();
  }) }, swingFields(s, model), h("div", {}, h("button", {}, "Save changes")));
  const found = Object.keys(A.values).length > 0, measured = model.kinds[A.kind ?? A.stroke] ?? [], labels = Object.fromEntries(measured.map(m => [m.key, m.label]));
  const side = { right: "right", left: "left" }[s.arm_found];
  const setArm = arm => act(async () => {
    await api("PATCH", path, { arm });
    await api("POST", path + "/analysis");
    reload();
  });
  const askArm = s.arm === "auto" && side && !s.arm_sure ? h("div", { class: "panel" }, h("h2", {}, "Which arm holds the racket?"),
    h("p", {}, `It looks like the ${side} arm, drawn in yellow, but one swing isn't always enough to tell. The measurements are only right if the arm is.`),
    h("div", { class: "row" }, h("button", { onclick: setArm("right") }, "Right arm"), h("button", { onclick: setArm("left") }, "Left arm"))) : null;
  const again = h("button", { onclick: act(async () => { await api("POST", path + "/analysis"); reload(); }) }, "Analyse again");
  const verdict = (m, v) => m.low === null || v === undefined ? "Unknown" : v < m.low ? "Below" : v > m.high ? "Above" : "Inside";

  const advice = !found ? h("p", {}, "This swing was analysed by an older version. Analyse it again to get key moments and measurements.")
    : !model.about ? modelNote(model)
    : outdated(s, model) ? h("div", { class: "panel" }, h("p", {}, "This swing was measured with another pose model than the expert ranges, so the two don't fit together. Analyse it again to compare it and get tips."), again)
    : s.tips.length ? h("div", { class: "side" }, h("h2", {}, "What to work on"), h("ul", { class: "tips" }, s.tips.map(t => h("li", {}, h("b", {}, labels[t.key]), h("br"), t.tip))),
        h("p", { class: "small soft" }, "The wording of these tips is a draft that no coach has checked, and one swing can be a poor example. Look for what comes back in several swings."))
    : h("p", {}, "No tips for this swing. The table below compares each measurement with the experts.");

  return {
    el: h("div", { class: "side" },
      h("div", { class: "top" }, h("h1", {}, swingTitle(s)), h("div", { class: "row" },
        others.length ? h("select", { style: "width:220px", "aria-label": "Compare with another swing", onchange: e => { location.hash = `#/compare/${s.id}/${e.target.value}`; } },
          h("option", { value: "" }, "Compare with..."), others.map(o => h("option", { value: o.id }, `${swingTitle(o)}. ${added(o)}`))) : null,
        h("a", { class: "button", href: `#/progress/${encodeURIComponent(s.player)}` }, "Progress"))),
      h("div", { class: "review" },
        h("div", { class: "side" }, film.el, ui.el, h("div", { class: "panel" }, h("h2", {}, "Racket-hand speed"), h("p", { class: "small soft" }, "In torso lengths per second. Click to go to that moment."), chart.el)),
        h("div", { class: "side" }, askArm, advice, found ? null : h("div", {}, again),
          h("details", { open: !found }, h("summary", {}, "Player, stroke and racket arm"), h("p", { class: "small soft" }, "The racket arm is drawn in yellow. If it's the wrong arm, change it here."), form)),
        h("div", { class: "numbers" },
          A.moments.length ? h("div", { class: "moments" }, A.moments.map((m, i) => h("button", { onclick: () => ui.go(m.seconds) }, h("img", { src: `/api${path}/moments/${i}?made=${A.made ?? ""}`, alt: "" }), m.name))) : null,
          found ? h("div", { class: "scroll" }, h("table", { class: "stats" },
            h("thead", {}, h("tr", {}, ["Measurement", "This swing", ...(model.about ? ["Expert range", "Result", "Used for tips"] : [])].map(t => h("th", { scope: "col" }, t)))),
            h("tbody", {}, measured.map(m => h("tr", {}, h("th", { scope: "row" }, m.label), h("td", { class: "num" }, withUnit(m, A.values[m.key])),
              model.about ? [h("td", { class: "num" }, range(m)), h("td", {}, verdict(m, A.values[m.key])), h("td", {}, m.used_for_tips ? "Yes" : "No")] : null))))) : null,
          model.about && s.stroke === "auto" ? h("p", { class: "small soft" }, `The stroke was recognized by “${model.about.name}”, which was right for ${Math.round(model.about.accuracy * 100)}% of ${model.about.clips} practice swings by ${model.about.players} players it hadn't seen.`) : null))),
    ready: ui.start, leave: ui.stop,
  };
}

/** Two swings, lined up at peak hand speed. Shared time 0 is that moment. */
export async function compareView(a, b) {
  const items = await Promise.all([a, b].map(id => api("GET", `/swings/${id}`)));
  if (items.some(s => s.status !== "ready")) throw Error("Both swings must be analysed before you can compare them.");
  const [model, ...R] = await Promise.all([api("GET", "/model"), ...items.map(s => api("GET", `/swings/${s.id}/results`))]);
  const films = items.map((s, i) => player(s.id, R[i])), peaks = R.map(r => r.peak);
  const first = Math.max(...peaks.map(p => -p)), last = Math.min(...films.map((f, i) => f.last - peaks[i]));
  const seek = t => films.forEach((f, i) => { f.video.currentTime = Math.max(0, t + peaks[i]); });
  const names = items.map((s, i) => `${"AB"[i]}: ${swingTitle(s)}`);
  const chart = lineChart({ label: "Racket-hand speed of both swings", unit: "torso lengths/s", onSeek: t => ui.go(t), marks: [{ x: 0, label: R.every(r => r.stroke === "serve") ? "Contact" : R.some(r => r.stroke === "serve") ? "Peak speed or contact" : "Peak speed" }],
    series: R.map((r, i) => ({ name: "AB"[i], color: COLORS[i], points: r.speed.map((v, k) => [k / r.fps - peaks[i], v]).filter(p => p[0] >= first && p[0] <= last) })) });
  const ui = controls({ films, at: () => films[0].video.currentTime - peaks[0], seek, first, last, shift: peaks, onTime: chart.cursor });
  const key = i => h("span", { class: "key", style: `background:${COLORS[i]}` });
  const both = R.every(r => Object.keys(r.values).length) && R[0].stroke === R[1].stroke;
  // One- and two-handed backhands have the same measurements, but not the same expert ranges.
  const kinds = R.map(r => r.kind ?? r.stroke), measured = model.kinds[kinds[0] === kinds[1] ? kinds[0] : R[0].stroke] ?? [];
  const ranges = measured.some(m => m.low !== null);
  return {
    el: h("div", { class: "side" }, h("h1", {}, "Compare swings"),
      h("div", { class: "two" }, films.map((f, i) => h("div", { class: "side" }, h("h2", {}, key(i), h("a", { href: `#/swing/${items[i].id}` }, names[i])), h("p", { class: "small soft" }, added(items[i])), f.el))),
      ui.el,
      h("div", { class: "panel" }, h("h2", {}, "Racket-hand speed"), h("p", { class: "small soft" }, "In torso lengths per second. Both swings are lined up at their peak, or at contact for serves."),
        h("p", { class: "small row" }, [0, 1].map(i => h("span", {}, key(i), "AB"[i]))), chart.el),
      both ? h("div", { class: "scroll" }, h("table", { class: "stats" },
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Measurement"), [0, 1].map(i => h("th", { scope: "col" }, key(i), "AB"[i])), h("th", { scope: "col" }, "B minus A"), ranges ? h("th", { scope: "col" }, "Expert range") : null)),
        h("tbody", {}, measured.map(m => {
          const [x, y] = R.map(r => r.values[m.key]), d = y - x;
          return h("tr", {}, h("th", { scope: "row" }, `${m.label} (${m.unit})`), h("td", { class: "num" }, number(m, x)), h("td", { class: "num" }, number(m, y)), h("td", { class: "num" }, Number.isFinite(d) ? (d > 0 ? "+" : "") + number(m, d) : "Unknown"), ranges ? h("td", { class: "num" }, range(m)) : null);
        })))) : h("p", {}, "Measurements can only be compared between two swings of the same stroke."),
      both ? h("p", { class: "small soft" }, "Two swings by the same player are never identical, so small differences mean little.") : null),
    ready: () => {
      // A video can only be moved once it has loaded.
      Promise.all(films.map(f => new Promise(ok => { if (f.video.readyState) ok(); else f.video.onloadedmetadata = ok; }))).then(() => seek(0));
      ui.start();
    },
    leave: ui.stop,
  };
}

export async function progressPage(wanted) {
  const [all, model] = await Promise.all([api("GET", "/swings"), api("GET", "/model")]);
  const measured = all.filter(s => Object.keys(s.values).length), players = [...new Set(measured.map(s => s.player))].sort();
  if (!players.length) {
    return { el: h("div", { class: "empty" }, h("h1", {}, "No progress to show yet"), h("p", {}, "Import swings from different days, and this page shows how each measurement changes."), h("a", { class: "button main", href: "#/swings/new" }, "New swing")) };
  }
  const holder = h("div", { class: "side" });
  const strokes = h("div", {}), kindOf = s => s.kind ?? s.found;
  function pick(who) {
    // Different strokes can't share a chart. Start with the one that has the most swings.
    const own = measured.filter(s => s.player === who), count = k => own.filter(s => kindOf(s) === k).length;
    const kinds = Object.keys(model.kinds).filter(count), most = kinds.reduce((a, b) => count(b) > count(a) ? b : a);
    strokes.replaceChildren(...(kinds.length > 1 ? [h("label", {}, "Stroke", h("select", { onchange: e => show(who, e.target.value) }, kinds.map(k => h("option", { value: k, selected: k === most }, kindName(k)))))] : []));
    show(who, most);
  }
  function show(who, kind) {
    const old = measured.filter(s => s.player === who && outdated(s, model)).length;
    const mine = measured.filter(s => s.player === who && kindOf(s) === kind).sort((a, b) => a.date.localeCompare(b.date)), days = [...new Set(mine.map(s => s.date))];
    const order = [...model.kinds[kind]].sort((a, b) => b.used_for_tips - a.used_for_tips);
    const card = m => {
      const points = mine.filter(s => s.values[m.key] !== undefined).map(s => ({ id: s.id, date: s.date, value: s.values[m.key] }));
      if (!points.length) return null;
      const now = middle(points.filter(p => p.date === points.at(-1).date).map(p => p.value));
      return h("div", { class: "panel" }, h("h2", {}, m.label), h("p", { class: "small" }, h("b", { class: "num" }, withUnit(m, now)), ` on the last day${m.low === null ? "" : `. Experts: ${range(m)}`}`),
        historyChart({ ...m, label: `${m.label} over time`, points, open: id => { location.hash = `#/swing/${id}`; } }));
    };
    holder.replaceChildren(
      h("p", {}, `${mine.length} ${kindName(kind).toLowerCase()}${mine.length === 1 ? "" : "s"} on ${days.length} ${days.length === 1 ? "day" : "days"}. Each dot is one swing${days.length > 1 ? ", and the line follows the middle value of each day" : ""}.${model.about ? " The shaded area is where most expert swings are." : ""}`),
      old ? h("p", {}, `${old} of this player's swings ${old === 1 ? "was" : "were"} measured with another pose model and may not be comparable. Open and analyse ${old === 1 ? "it" : "them"} again.`) : null,
      mine.length < 6 || days.length < 2 ? h("p", { class: "soft" }, "One swing varies a lot from the next. Import a few swings from each day before you read anything into a change.") : null,
      h("div", { class: "cards" }, order.map(card)),
      h("details", {}, h("summary", {}, "Show as a table"), h("div", { class: "scroll" }, h("table", { class: "stats" },
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Measurement"), mine.map(s => h("th", { scope: "col" }, h("a", { href: `#/swing/${s.id}` }, plainDate(s.date)))))),
        h("tbody", {}, order.map(m => h("tr", {}, h("th", { scope: "row" }, `${m.label} (${m.unit})`), mine.map(s => h("td", { class: "num" }, number(m, s.values[m.key]))))))))));
  }
  const who = players.includes(wanted) ? wanted : players[0];
  pick(who);
  return { el: h("div", { class: "side" }, h("div", { class: "top" }, h("h1", {}, players.length > 1 ? "Progress" : `Progress, ${who}`), h("a", { class: "button main", href: "#/swings/new" }, "New swing")),
    modelNote(model), players.length > 1 ? choice("Player", players.map(p => [p, p]), who, pick) : null, strokes, holder) };
}
