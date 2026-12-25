import { act, api, clock, drawCourt, h, notice, sharp } from "./util.js";

const label = n => n.replaceAll("_", " ").replace("center", "centre mark");
const YELLOW = "#ffd21f", RED = "#ff4d3d";

export async function calibrateView(session, done) {
  const court = await api("GET", "/court?sport=" + session.sport), names = Object.keys(court.landmarks);
  const [HALF_W, HALF_H] = court.view;
  const url = t => `/api/sessions/${session.id}/frame?at=${t}`;
  const points = { ...session.calibration?.points }, img = new Image();
  const [W, H] = session.video.size;
  let current = names.find(n => !points[n]) ?? names[0], fit = session.calibration;
  let looking = false, found = false;
  let turn = 0, mouse = [W / 2, H / 2], timer;

  const picture = h("canvas", { class: "picture", tabIndex: 0, width: W, height: H,
    "aria-label": "Picture of the court. Click to place the point. Arrow keys move it by one pixel." });
  const plan = h("canvas", { "aria-label": "Map of the court points" });
  const zoom = h("canvas", { width: 580, height: 360, "aria-hidden": "true" });
  const ask = h("h2"), state = h("p", { class: "small", role: "status" }), tips = h("div", { class: "side" });
  const save = h("button", { class: "main", onclick: act(async () => {
    await api("POST", `/sessions/${session.id}/calibration`, { points, save: true });
    done();
  }) }, "Use this court");
  const remove = h("button", { onclick: () => { delete points[current]; changed(); } }, "Remove point");

  const again = h("button", { onclick: () => look() }, "Find the lines for me");

  function drawPicture() {
    const c = picture.getContext("2d"), s = W / 500;
    c.drawImage(img, 0, 0, W, H);
    if (fit) {
      c.strokeStyle = YELLOW;
      c.lineWidth = s * .6;
      for (const l of fit.lines) { c.beginPath(); l.forEach(p => c.lineTo(...p)); c.stroke(); }
    }
    for (const [n, [x, y]] of Object.entries(points)) {
      c.strokeStyle = n === current ? "#fff" : RED;
      c.lineWidth = s * .7;
      c.beginPath(); c.arc(x, y, 5 * s, 0, 7);
      c.moveTo(x - 2 * s, y); c.lineTo(x + 2 * s, y); c.moveTo(x, y - 2 * s); c.lineTo(x, y + 2 * s);
      c.stroke();
    }
  }
  function drawPlan() {
    const [c, w] = sharp(plan, HALF_H / HALF_W), [at] = drawCourt(c, w, court);
    for (const n of names) {
      c.beginPath(); c.arc(...at(court.landmarks[n]), n === current ? 9 : 6, 0, 7);
      c.fillStyle = n === current ? "#fff" : points[n] ? RED : "#86a598";
      c.fill();
    }
  }
  function drawZoom() {
    const c = zoom.getContext("2d"), w = W / 20, hh = w * 360 / 580, [x, y] = mouse;
    const k = img.width / W;
    c.fillStyle = "#111"; c.fillRect(0, 0, 580, 360);
    c.drawImage(img, (x - w / 2) * k, (y - hh / 2) * k, w * k, hh * k, 0, 0, 580, 360);
    c.strokeStyle = YELLOW; c.lineWidth = 2;
    c.beginPath(); c.moveTo(290, 140); c.lineTo(290, 220); c.moveTo(250, 180); c.lineTo(330, 180); c.stroke();
  }
  function draw() {
    drawPicture(); drawPlan(); drawZoom();
    ask.textContent = looking && !Object.keys(points).length ? "Looking for the court" : found ? "Check the court" : (points[current] ? "Selected: " : "Click: ") + label(current);
    remove.disabled = !points[current];
    save.disabled = !fit;
    tips.replaceChildren(...(fit?.advice ?? []).map(t => h("p", { class: "hint small" }, t)));
  }

  /** The points changed: fit them again on the server, after a short pause. */
  function changed() {
    found = false;
    fit = null; draw();
    const count = Object.keys(points).length, mine = ++turn;
    clearTimeout(timer);
    if (count < court.min_points) {
      state.textContent = `${count} points marked. At least ${court.min_points} are needed, and 8 or more are better.`;
      return;
    }
    state.textContent = "Checking...";
    timer = setTimeout(async () => {
      let found = null, problem = "";
      try { found = await api("POST", `/sessions/${session.id}/calibration`, { points }); } catch (e) { problem = e.message; }
      if (mine !== turn) return;
      fit = found;
      if (fit) describe(); else state.textContent = problem;
      draw();
    }, 250);
  }
  function describe() {
    const n = Object.keys(points).length, cm = v => Math.round(v * 100) + " cm";
    state.textContent = found
      ? `Found ${n} points. Check that the yellow lines cover the real ones. To correct a point, choose it on the map and click its right place.`
      : fit.error === null
      ? `The lines fit ${n} points. Mark 8 or more to measure the error.`
      : `Typical error ${cm(fit.error)} with ${n} points. Largest: ${cm(fit.worst.error)} at ${label(fit.worst.name)}. Check that the yellow lines cover the real ones.`;
    if (fit.height) state.textContent += ` Camera height: about ${fit.height.toFixed(1)} m.`;
  }
  /** Let the app look for the lines. Whatever the user does in the meantime goes first. */
  async function look() {
    const mine = ++turn;
    clearTimeout(timer);
    looking = true; again.disabled = true;
    ask.textContent = "Looking for the court";
    state.textContent = "This takes a few seconds. You can also start clicking.";
    let c = null, problem = "";
    try { c = await api("GET", `/sessions/${session.id}/calibration/found`); } catch (e) { problem = e.message; }
    looking = false; again.disabled = false;
    if (mine !== turn) return;
    if (c) {
      for (const n of names) delete points[n];
      Object.assign(points, c.points);
      fit = c; found = true;
      current = names.find(n => points[n]);
      mouse = points[current];
      describe();
    } else state.textContent = problem;
    draw();
  }
  const spot = e => {
    const r = picture.getBoundingClientRect();
    return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height];
  };
  const next = () => {
    const i = names.indexOf(current), order = [...names.slice(i + 1), ...names.slice(0, i)];
    current = order.find(n => !points[n]) ?? order[0];
  };
  picture.onclick = e => {
    const fresh = !points[current];
    points[current] = mouse = spot(e);
    if (fresh) next();
    changed();
  };
  picture.onmousemove = e => { mouse = spot(e); drawZoom(); };
  picture.onkeydown = e => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d || !points[current]) return;
    e.preventDefault();
    const [x, y] = points[current];
    points[current] = mouse = [Math.min(W, Math.max(0, x + d[0])), Math.min(H, Math.max(0, y + d[1]))];
    changed();
  };
  plan.onclick = e => {
    const r = plan.getBoundingClientRect(), s = r.width / (2 * HALF_W);
    const x = (e.clientX - r.left) / s - HALF_W, y = HALF_H - (e.clientY - r.top) / s;
    const far = n => Math.hypot(court.landmarks[n][0] - x, court.landmarks[n][1] - y);
    current = names.reduce((a, b) => far(a) <= far(b) ? a : b);
    if (points[current]) mouse = points[current];
    draw();
  };
  const show = t => new Promise(ok => {
    img.onload = () => { ok(); draw(); };
    img.onerror = () => { ok(); notice("This moment of the video can't be shown. Choose another one."); };
    img.src = url(t);
  });

  const time = h("output", { class: "num" }, "0:00");
  const slider = h("input", { type: "range", min: "0", max: String(Math.max(0, session.video.seconds - .5)), step: "0.5", value: "0",
    oninput: e => { time.textContent = clock(e.target.value); }, onchange: e => show(e.target.value) });
  const same = session.same_size.length ? h("label", {}, "Same camera position as",
    h("select", { onchange: async e => {
      try {
        await api("POST", `/sessions/${session.id}/calibration/copy`, { from: e.target.value });
        done();
      } catch (err) { notice(err.message); }
    } }, h("option", { value: "" }, "Choose a session"), session.same_size.map(s => h("option", { value: s.id }, s.name)))) : null;

  await show(0);
  return {
    el: h("div", {},
      h("div", { class: "top" }, h("div", {}, h("h1", {}, "Mark the court"),
        h("p", { class: "soft" }, "The app looks for the lines itself. You can also click each point where the lines meet, on their outer edge, and skip points that you can't see. “Near” is the end closest to the camera."))),
      h("div", { class: "calibrate" },
        h("div", { class: "side" }, picture, h("label", { class: "small" }, h("span", {}, "Picture at ", time), slider)),
        h("div", { class: "side" }, ask, zoom, h("div", { class: "row" },
          h("button", { onclick: () => { next(); draw(); } }, "Skip"), remove, again), state, tips, save, plan, same))),
    ready: () => {
      if (fit) { describe(); draw(); } else if (Object.keys(points).length) changed(); else { draw(); look(); }
      addEventListener("resize", draw);
    },
    leave: () => { turn++; clearTimeout(timer); removeEventListener("resize", draw); },
  };
}
