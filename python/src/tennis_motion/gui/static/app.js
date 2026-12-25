import { calibrateView } from "./calibrate.js";
import { dashboardView } from "./dashboard.js";
import { compareView, newSwingView, progressPage, swingsView, swingTitle, swingView } from "./swings.js";
import { accuracyTable, act, api, h, notice, plainDate, upload } from "./util.js";

const root = document.getElementById("view");
let leave = () => {}, turn = 0;

function put(view, title = "") {
  leave();
  leave = view.leave ?? (() => {});
  root.replaceChildren(view.el);
  document.title = title ? `${title} - Tennis Motion AI` : "Tennis Motion AI";
  view.ready?.();
}

const SPORTS = { tennis: "Tennis", badminton: "Badminton" };
const STATUS = { // what it means, and the next step
  "no video": ["No video", null],
  "needs court": ["Court not marked yet", "Mark court"],
  "needs analysis": ["Not analysed yet", "Analyse"],
  analysing: ["Being analysed", "Show progress"],
  ready: ["Analysed", "Open"],
};

async function home() {
  const all = await api("GET", "/sessions");
  const add = h("a", { class: "button main", href: "#/new" }, "New match");
  const remove = s => act(async () => {
    if (!confirm(`Delete “${s.name}”, with its imported copy of the video and its results? Your original video file isn't touched.`)) return;
    await api("DELETE", `/sessions/${s.id}`);
    await route();
  });
  const item = s => h("li", {},
    s.status === "no video" ? h("div", { class: "thumb" }) : h("img", { class: "thumb", src: `/api/sessions/${s.id}/frame`, alt: "", loading: "lazy" }),
    h("div", {}, h("h2", {}, s.name), h("p", { class: "soft small" },
      `${SPORTS[s.sport]}: ${s.players.map(p => p.name).join(" and ")}, ${plainDate(s.created.slice(0, 10))}. ${STATUS[s.status][0]}.`)),
    h("div", { class: "row" },
      STATUS[s.status][1] ? h("a", { class: "button", href: `#/session/${s.id}` }, STATUS[s.status][1]) : null,
      h("button", { class: "danger", disabled: s.status === "analysing", "aria-label": `Delete ${s.name}`, onclick: remove(s) }, "Delete")));
  if (all.length) {
    const A = await api("GET", "/accuracy");
    const checked = `${A.rallies} ${A.rallies === 1 ? "rally" : "rallies"} of ${A.matches} ${A.matches === 1 ? "match" : "matches"}`;
    return { el: h("div", {}, h("div", { class: "top" }, h("h1", {}, "Matches"), add), h("ul", { class: "sessions" }, all.map(item)),
      A.table.length ? accuracyTable(A.table, checked) : null) };
  }
  return { el: h("div", { class: "empty" }, h("h1", {}, "See how both players move"),
    h("p", {}, "Import a video of a tennis or badminton singles match. You mark the court once, and the program follows both players and shows them on a map from above."),
    h("p", { class: "soft" }, "Film with a fixed, raised camera that sees the whole court. Videos stay on this computer."), add) };
}

function newSession() {
  const player = (n, note) => h("div", { class: "pair" },
    h("label", {}, `Player ${n}`, h("small", {}, note), h("input", { name: `name${n}`, required: true, maxLength: 60, value: `Player ${n}` })),
    h("label", {}, "Racket hand", h("small", {}, "\u00a0"),
      h("select", { name: `hand${n}` }, h("option", { value: "right" }, "Right"), h("option", { value: "left" }, "Left"))));
  const bar = h("progress", { max: 1, value: 0, "aria-label": "Import progress" });
  const wait = h("div", { hidden: true }, h("p", {}, "Importing the video..."), bar);
  const go = h("button", { class: "main" }, "Import video");
  const form = h("form", { onsubmit: async e => {
    e.preventDefault();
    const d = new FormData(form);
    let s;
    go.disabled = true; wait.hidden = false;
    try {
      const players = [1, 2].map(i => ({ name: d.get(`name${i}`), hand: d.get(`hand${i}`) }));
      s = await api("POST", "/sessions", { name: d.get("name"), players, sport: d.get("sport") });
      await upload(`/sessions/${s.id}`, d.get("file"), v => { bar.value = v; });
      location.hash = `#/session/${s.id}`;
    } catch (err) {
      if (s) await api("DELETE", `/sessions/${s.id}`).catch(() => {}); // only the empty session made above
      notice(err.message);
      go.disabled = false; wait.hidden = true;
    }
  } },
    h("label", {}, "Video", h("small", {}, "A fixed camera that sees the whole court. With an iPhone: hold it sideways, use the 0.5x lens, and fix it 3 m high or higher if you can."),
      h("input", { type: "file", name: "file", accept: "video/*,.mkv,.avi", required: true, onchange: e => {
        const f = e.target.files[0], n = form.elements.namedItem("name");
        if (f && !n.value) n.value = f.name.replace(/\.[^.]+$/, "").slice(0, 100);
      } })),
    h("label", {}, "Sport", h("small", {}, "Badminton shows where the players move. The shuttle and the strokes aren't measured yet."),
      h("select", { name: "sport" }, Object.entries(SPORTS).map(([value, text]) => h("option", { value }, text)))),
    h("label", {}, "Session name", h("input", { name: "name", required: true, maxLength: 100 })),
    player(1, "Starts at the end near the camera"), player(2, "Starts at the far end"),
    wait, h("div", { class: "row" }, go, h("a", { class: "button", href: "#/" }, "Cancel")));
  return { el: h("div", {}, h("div", { class: "top" }, h("h1", {}, "New match")), form) };
}

function timeLeft(s) {
  if (s === null) return "Estimating the time...";
  return s < 60 ? "Less than a minute left" : `About ${Math.round(s / 60)} min left`;
}

function startView(s, path, recalibrate) {
  const failed = s.job?.state === "failed";
  const start = act(async () => { await api("POST", path + "/analysis"); route(); });
  return { el: h("div", { class: "work" }, h("h1", {}, failed ? "The analysis stopped" : "Ready to analyse"),
    failed ? h("p", { class: "problem", role: "alert" }, s.job.error) : null,
    s.job?.state === "cancelled" ? h("p", {}, "You cancelled the last analysis.") : null,
    recalibrate ? h("p", {}, "This finds both players in the whole video. Without a graphics card it can take longer than the video itself. You can leave this page, but keep the program running.") : null,
    h("div", { class: "row" }, h("button", { class: "main", onclick: start }, failed ? "Try again" : "Analyse video"),
      recalibrate ? h("button", { onclick: recalibrate }, "Mark court again") : null)) };
}

function progressView(s, path) {
  const step = h("p", { role: "status" }), bar = h("progress", { max: 1, value: 0, "aria-label": "Analysis progress" });
  const eta = h("p", { class: "soft num" });
  let timer, gone = false;
  const show = job => {
    if (step.textContent !== job.step) step.textContent = job.step;
    bar.value = job.share;
    eta.textContent = job.state === "running" ? `${Math.floor(job.share * 100)}%. ${timeLeft(job.seconds_left)}` : "";
  };
  const poll = async () => {
    try {
      const now = await api("GET", path);
      if (gone) return;
      if (now.status !== "analysing") { route(); return; }
      show(now.job);
    } catch (e) { if (gone) return; notice(e.message); }
    timer = setTimeout(poll, 1000);
  };
  show(s.job);
  return {
    el: h("div", { class: "work" }, h("h1", {}, "Analysing"), step, bar, eta,
      h("div", { class: "row" }, h("button", { onclick: act(() => api("DELETE", path + "/analysis")) }, "Cancel analysis"))),
    ready: () => { timer = setTimeout(poll, 250); },
    leave: () => { gone = true; clearTimeout(timer); },
  };
}

function sessionView(s, page) {
  const base = `#/session/${s.id}`;
  const recalibrate = () => { location.hash = base + "/court"; };
  const back = () => { if (location.hash === base) route(); else location.hash = base; };
  if (s.status === "no video") throw Error("This session has no video. Delete it and make a new one.");
  if (s.status === "analysing") return progressView(s, `/sessions/${s.id}`);
  if (s.status === "needs court" || page === "court") return calibrateView(s, back);
  if (s.status === "ready") return dashboardView(s, { reload: route, recalibrate });
  return startView(s, `/sessions/${s.id}`, recalibrate);
}

function oneSwing(s) {
  const path = `/swings/${s.id}`;
  if (s.status === "no video") throw Error("This swing has no video. Delete it and make a new one.");
  if (s.status === "analysing") return progressView(s, path);
  return s.status === "ready" ? swingView(s, route) : startView(s, path);
}

/** -> [view, title] */
async function page(name, id, sub) {
  if (name === "new") return [newSession(), "New match"];
  if (name === "session" && id) {
    const s = await api("GET", `/sessions/${id}`);
    return [await sessionView(s, sub), s.name];
  }
  if (name === "swings") return id === "new" ? [await newSwingView(), "New swing"] : [await swingsView(route), "Swings"];
  if (name === "swing" && id) {
    const s = await api("GET", `/swings/${id}`);
    return [await oneSwing(s), swingTitle(s)];
  }
  if (name === "compare" && id && sub) return [await compareView(id, sub), "Compare swings"];
  if (name === "progress") return [await progressPage(id && decodeURIComponent(id)), "Progress"];
  return [await home(), "Matches"];
}

const SWING_PAGES = ["swings", "swing", "compare", "progress"];
async function route() {
  const mine = ++turn, [, ...parts] = location.hash.split("/");
  let view, title = "";
  try {
    [view, title] = await page(...parts);
  } catch (e) {
    view = { el: h("div", { class: "empty" }, h("h1", {}, "This page can't be shown"), h("p", {}, e.message), h("a", { class: "button", href: "#/" }, "Start page")) };
  }
  if (mine !== turn) return; // the user has already moved on
  const swings = SWING_PAGES.includes(parts[0]);
  for (const a of document.querySelectorAll("nav a")) {
    if ((a.id === "to-swings") === swings) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  put(view, title);
}
addEventListener("hashchange", route);
route();
