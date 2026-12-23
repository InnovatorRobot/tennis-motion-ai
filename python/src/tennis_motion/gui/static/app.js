import { calibrateView } from "./calibrate.js";
import { dashboardView } from "./dashboard.js";
import { act, api, h, notice } from "./util.js";

const root = document.getElementById("view"), where = document.getElementById("where");
let leave = () => {}, turn = 0;

function put(view, title = "") {
  leave();
  leave = view.leave ?? (() => {});
  root.replaceChildren(view.el);
  where.textContent = title;
  document.title = title ? `${title} - Tennis Motion AI` : "Tennis Motion AI";
  view.ready?.();
}

const STATUS = { // what it means, and the next step
  "no video": ["No video", null],
  "needs court": ["Court not marked yet", "Mark court"],
  "needs analysis": ["Not analysed yet", "Analyse"],
  analysing: ["Being analysed", "Show progress"],
  ready: ["Analysed", "Open"],
};

async function home() {
  const all = await api("GET", "/sessions");
  const add = h("a", { class: "button main", href: "#/new" }, "New session");
  const remove = s => act(async () => {
    if (!confirm(`Delete “${s.name}”, with its imported copy of the video and its results? Your original video file isn't touched.`)) return;
    await api("DELETE", `/sessions/${s.id}`);
    await route();
  });
  const item = s => h("li", {},
    s.status === "no video" ? h("div", { class: "thumb" }) : h("img", { class: "thumb", src: `/api/sessions/${s.id}/frame`, alt: "", loading: "lazy" }),
    h("div", {}, h("h2", {}, s.name), h("p", { class: "soft small" },
      `${s.players.map(p => p.name).join(" and ")}, ${new Date(s.created).toLocaleDateString(undefined, { dateStyle: "medium" })}. ${STATUS[s.status][0]}.`)),
    h("div", { class: "row" },
      STATUS[s.status][1] ? h("a", { class: "button", href: `#/session/${s.id}` }, STATUS[s.status][1]) : null,
      h("button", { class: "danger", disabled: s.status === "analysing", "aria-label": `Delete ${s.name}`, onclick: remove(s) }, "Delete")));
  if (all.length) {
    return { el: h("div", {}, h("div", { class: "top" }, h("h1", {}, "Sessions"), add), h("ul", { class: "sessions" }, all.map(item))) };
  }
  return { el: h("div", { class: "empty" }, h("h1", {}, "See how both players move"),
    h("p", {}, "Import a video of a singles match. You mark the court once, and the program follows both players and shows them on a map from above."),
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
      s = await api("POST", "/sessions", { name: d.get("name"), players });
      await upload(s.id, d.get("file"), v => { bar.value = v; });
      location.hash = `#/session/${s.id}`;
    } catch (err) {
      if (s) await api("DELETE", `/sessions/${s.id}`).catch(() => {}); // only the empty session made above
      notice(err.message);
      go.disabled = false; wait.hidden = true;
    }
  } },
    h("label", {}, "Video", h("small", {}, "A fixed camera that sees the whole court"),
      h("input", { type: "file", name: "file", accept: "video/*,.mkv,.avi", required: true, onchange: e => {
        const f = e.target.files[0], n = form.elements.namedItem("name");
        if (f && !n.value) n.value = f.name.replace(/\.[^.]+$/, "").slice(0, 100);
      } })),
    h("label", {}, "Session name", h("input", { name: "name", required: true, maxLength: 100 })),
    player(1, "Starts at the end near the camera"), player(2, "Starts at the far end"),
    wait, h("div", { class: "row" }, go, h("a", { class: "button", href: "#/" }, "Cancel")));
  return { el: h("div", {}, h("div", { class: "top" }, h("h1", {}, "New session")), form) };
}

function upload(id, file, progress) {
  return new Promise((ok, fail) => { // fetch can't report upload progress
    const x = new XMLHttpRequest();
    x.open("PUT", `/api/sessions/${id}/video?name=${encodeURIComponent(file.name)}`);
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

function timeLeft(s) {
  if (s === null) return "Estimating the time...";
  return s < 60 ? "Less than a minute left" : `About ${Math.round(s / 60)} min left`;
}

function startView(s, recalibrate) {
  const failed = s.job?.state === "failed";
  const start = act(async () => { await api("POST", `/sessions/${s.id}/analysis`); route(); });
  return { el: h("div", { class: "work" }, h("h1", {}, failed ? "The analysis stopped" : "Ready to analyse"),
    failed ? h("p", { class: "problem", role: "alert" }, s.job.error) : null,
    s.job?.state === "cancelled" ? h("p", {}, "You cancelled the last analysis.") : null,
    h("p", {}, "This finds both players in the whole video. Without a graphics card it can take several times as long as the video. You can leave this page, but keep the program running."),
    h("div", { class: "row" }, h("button", { class: "main", onclick: start }, failed ? "Try again" : "Analyse video"),
      h("button", { onclick: recalibrate }, "Mark court again"))) };
}

function progressView(s) {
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
      const now = await api("GET", `/sessions/${s.id}`);
      if (gone) return;
      if (now.status !== "analysing") { route(); return; }
      show(now.job);
    } catch (e) { if (gone) return; notice(e.message); }
    timer = setTimeout(poll, 1000);
  };
  show(s.job);
  return {
    el: h("div", { class: "work" }, h("h1", {}, "Analysing"), step, bar, eta,
      h("div", { class: "row" }, h("button", { onclick: act(() => api("DELETE", `/sessions/${s.id}/analysis`)) }, "Cancel analysis"))),
    ready: () => { timer = setTimeout(poll, 500); },
    leave: () => { gone = true; clearTimeout(timer); },
  };
}

function sessionView(s, page) {
  const base = `#/session/${s.id}`;
  const recalibrate = () => { location.hash = base + "/court"; };
  const back = () => { if (location.hash === base) route(); else location.hash = base; };
  if (s.status === "no video") throw Error("This session has no video. Delete it and make a new one.");
  if (s.status === "analysing") return progressView(s);
  if (s.status === "needs court" || page === "court") return calibrateView(s, back);
  if (s.status === "ready") return dashboardView(s, { reload: route, recalibrate });
  return startView(s, recalibrate);
}

async function route() {
  const mine = ++turn, [, page, id, sub] = location.hash.split("/");
  let view, title;
  try {
    if (page === "new") [view, title] = [newSession(), "New session"];
    else if (page === "session" && id) {
      const s = await api("GET", `/sessions/${id}`);
      [view, title] = [await sessionView(s, sub), s.name];
    } else view = await home();
  } catch (e) {
    view = { el: h("div", { class: "empty" }, h("h1", {}, "This page can't be shown"), h("p", {}, e.message), h("a", { class: "button", href: "#/" }, "All sessions")) };
  }
  if (mine === turn) put(view, title); // otherwise the user has already moved on
}
addEventListener("hashchange", route);
route();
