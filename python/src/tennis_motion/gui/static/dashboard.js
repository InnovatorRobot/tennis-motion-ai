import { accuracyTable, act, api, choice, clock, COLORS, drawCourt, h, notice, sharp } from "./util.js";

let resume = null; // where the video was before a change of ends
const TRAIL = 2, BALL_TRAIL = .5; // seconds
const RUN_UP = .5; // seconds of video to show before a rally starts

const STROKES = ["forehand", "backhand", "serve", "overhead", "unknown"];
const CALLS = { in: "In", out: "Out", unclear: "Too close to tell" };
const word = s => s[0].toUpperCase() + s.slice(1);
const share1 = v => Math.min(1, Math.max(0, v));
const hit = (seconds, player, stroke) => ({ kind: "hit", seconds, player: Number(player), stroke });
const pick = (name, options, now) => h("select", { "aria-label": name }, options.map(([text, value]) => h("option", { value: String(value), selected: value === now }, text)));

/** Position at time t, between two measurements. Null when it is unknown. */
function positionAt(player, fps, t) {
  const i = Math.floor(t * fps), a = player.xy[i], b = player.xy[i + 1] ?? a;
  if (!a) return null;
  const k = t * fps - i;
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
}

/** Start and end in seconds, and [shot, index] pairs, of every rally. */
function findRallies(R) {
  const all = new Map();
  const at = e => {
    if (!all.has(e.rally)) all.set(e.rally, { number: e.rally + 1, start: Infinity, end: 0, shots: [] });
    const r = all.get(e.rally);
    r.start = Math.min(r.start, e.seconds); r.end = Math.max(r.end, e.seconds);
    return r;
  };
  R.shots.forEach((s, i) => at(s).shots.push([s, i]));
  R.bounces.forEach(at);
  return [...all.values()].sort((a, b) => a.start - b.start);
}

/** Time spent per place, as a picture of the court area in one colour. */
function heatPicture(player, color, [HALF_W, HALF_H]) {
  // About as many cells for every court, so that a small one isn't blurred more.
  const cell = 76 / HALF_H, w = Math.round(2 * HALF_W * cell), hh = Math.round(2 * HALF_H * cell), r = 5, grid = new Float32Array(w * hh);
  for (const p of player.xy) {
    if (!p) continue;
    const x = (p[0] + HALF_W) * cell, y = (HALF_H - p[1]) * cell;
    for (let j = Math.max(0, Math.floor(y - r)); j <= Math.min(hh - 1, y + r); j++)
      for (let i = Math.max(0, Math.floor(x - r)); i <= Math.min(w - 1, x + r); i++)
        grid[j * w + i] += Math.exp(-((i - x) ** 2 + (j - y) ** 2) / 6);
  }
  const top = grid.reduce((a, b) => Math.max(a, b), 0) || 1;
  const canvas = h("canvas", { width: w, height: hh }), c = canvas.getContext("2d");
  const px = c.createImageData(w, hh), rgb = [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16));
  grid.forEach((v, i) => {
    const k = Math.sqrt(v / top); // the busiest places turn towards white
    rgb.forEach((q, n) => { px.data[i * 4 + n] = q + (255 - q) * Math.max(0, k - .6) * 1.8; });
    px.data[i * 4 + 3] = Math.min(1, k * 1.3) * 235;
  });
  c.putImageData(px, 0, 0);
  return canvas;
}

export async function dashboardView(session, { reload, recalibrate }) {
  const path = `/sessions/${session.id}`, names = session.players.map(p => p.name);
  const [court, R] = await Promise.all([api("GET", "/court?sport=" + session.sport), api("GET", path + "/results")]);
  const length = R.players[0].xy.length / R.fps;
  const heat = R.players.map((p, i) => heatPicture(p, COLORS[i], court.view));
  const rough = R.players.some(p => p.stats.error > .4);
  let rallies = findRallies(R);
  let pointing = null, opened = []; // what a click on the video does while correcting, and which rallies are open
  let from = 0, span = length, dragging = false; // the part of the video that the timeline shows
  let show = [true, true], showBall = Boolean(R.ball), mode = "live", frame, last = "";

  const video = h("video", { src: `/api${path}/preview.mp4`, playsInline: true, muted: true, preload: "auto" });
  const over = h("canvas", { "aria-hidden": "true" });
  const film = h("div", { class: "film", style: `--shape:${session.video.size[0] / session.video.size[1]}` }, video, over);
  const map = h("canvas", { id: "map", role: "img", "aria-label": "Court from above" });
  const lanes = h("canvas", { class: "lanes", tabIndex: 0, role: "slider", "aria-label": "Time",
    "aria-valuemin": "0", "aria-valuemax": String(Math.round(length)) });
  const toggle = () => { if (video.paused) video.play(); else video.pause(); };
  const play = h("button", { class: "main", style: "width:92px", onclick: toggle }, "Play");
  const time = h("span", { class: "num" }), where = h("p", { class: "small soft" });
  film.onclick = e => {
    if (!pointing) { toggle(); return; }
    const r = film.getBoundingClientRect();
    pointing((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  };
  video.onplay = video.onpause = () => { play.textContent = video.paused ? "Play" : "Pause"; };

  const seek = t => { video.currentTime = Math.min(Math.max(0, t), Math.max(0, length - .05)); };
  const share01 = e => { const r = e.currentTarget.getBoundingClientRect(); return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); };
  const drag = (canvas, to) => {
    canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); to(share01(e)); };
    canvas.onpointermove = e => { if (e.buttons) to(share01(e)); };
  };
  // While someone drags, the timeline stays where it is. Otherwise it would run away under the pointer.
  drag(lanes, k => { dragging = true; seek(from + k * span); });
  lanes.onpointerup = lanes.onpointercancel = () => { dragging = false; };
  const whole = h("canvas", { class: "whole", hidden: true, role: "img", "aria-label": "The whole video, with the part that the timeline shows" });
  drag(whole, k => seek(k * length));
  const range = h("span", { class: "small soft num" });
  const scroll = start => { from = Math.min(Math.max(0, start), Math.max(0, length - span)); };
  const zoom = v => { span = v; whole.hidden = span === length; scroll(video.currentTime - span / 2); update(true); };

  const jump = step => {
    const t = video.currentTime, starts = rallies.map(r => Math.max(0, r.start - RUN_UP));
    // "Previous" goes to the start of this rally first, like in a music player.
    const next = step > 0 ? starts.find(s => s > t + .05) : starts.findLast(s => s < t - 1.5) ?? starts[0];
    if (next !== undefined) seek(next);
  };
  const previous = h("button", { onclick: () => jump(-1) }, "Previous rally"), following = h("button", { onclick: () => jump(1) }, "Next rally");
  const which = h("span", { class: "small soft num" });
  const keys = e => {
    if (e.key === " " && e.target.closest?.("button, a, input, select, summary")) return;
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (e.key === " ") { e.preventDefault(); toggle(); }
    else if (step) { e.preventDefault(); seek(video.currentTime + step * (e.shiftKey ? 10 : 1)); }
  };

  function drawPlayer(c, w, at, s, p, i, t) {
    const now = positionAt(p, R.fps, t);
    if (now && R.camera) { // how far off the position can be, nearly all of it along the view of the camera
      const [x, y] = at(now), dx = now[0] - R.camera.x, dy = now[1] - R.camera.y;
      const long = R.foot_error * Math.hypot(dx, dy, R.camera.height) / R.camera.height;
      c.beginPath(); c.ellipse(x, y, Math.max(long, .45) * s, .45 * s, Math.atan2(-dy, dx), 0, 7);
      c.fillStyle = "#ffffff80"; c.fill();
    }
    c.strokeStyle = COLORS[i]; c.lineWidth = s / 6; c.lineCap = c.lineJoin = "round";
    c.beginPath();
    let gap = true;
    for (let j = Math.max(0, Math.ceil((t - TRAIL) * R.fps)); j <= t * R.fps; j++) {
      const q = p.xy[j];
      if (q) c[gap ? "moveTo" : "lineTo"](...at(q));
      gap = !q;
    }
    if (now && !gap) c.lineTo(...at(now));
    c.stroke();
    if (!now) return;
    const [x, y] = at(now);
    c.beginPath(); c.arc(x, y, s * .5, 0, 7);
    c.lineWidth = 2.5;
    if (p.seen[Math.floor(t * R.fps)]) { c.fillStyle = COLORS[i]; c.fill(); c.strokeStyle = "#fff"; }
    c.stroke();
    c.font = "600 14px system-ui"; c.fillStyle = "#fff"; c.textAlign = "center";
    const half = c.measureText(names[i]).width / 2;
    const text = [names[i], Math.min(w - half - 4, Math.max(half + 4, x)), y + (now[1] > 0 ? -s * .8 : s * .8 + 11)];
    c.strokeStyle = "#2b5a49"; c.lineWidth = 5; // keeps the name readable on top of a line
    c.strokeText(...text); c.fillText(...text);
  }
  /** Bounces that belong to a shot of the chosen players. */
  const landings = who => R.bounces.filter(b => b.shot !== null && who[R.shots[b.shot].player]);
  function drawBounce(c, at, s, b, now) {
    const [x, y] = at([b.x, b.y]), color = COLORS[R.shots[b.shot].player], r = Math.max(4.5, s * .28);
    if (b.call === "unclear") {
      c.beginPath(); c.arc(x, y, Math.max(r + 3, b.error * s), 0, 7); c.fillStyle = "#ffffff70"; c.fill();
    }
    c.beginPath(); c.arc(x, y, r, 0, 7); c.lineWidth = 2;
    if (b.call === "out") { c.strokeStyle = color; c.stroke(); }
    else { c.fillStyle = color; c.fill(); c.strokeStyle = "#fff"; c.stroke(); }
    if (now) { c.beginPath(); c.arc(x, y, r + 6, 0, 7); c.strokeStyle = "#fff"; c.stroke(); }
  }
  function drawMap(t) {
    const [c, w, height] = sharp(map, court.view[1] / court.view[0]);
    if (mode === "heat") heat.forEach((p, i) => { if (show[i]) c.drawImage(p, 0, 0, w, height); });
    const [at, s] = drawCourt(c, w, court);
    if (mode === "shots") for (const b of landings(show)) drawBounce(c, at, s, b, Math.abs(b.seconds - t) < .4);
    if (mode === "live") R.players.forEach((p, i) => { if (show[i]) drawPlayer(c, w, at, s, p, i, t); });
    const lost = names.filter((_, i) => show[i] && !positionAt(R.players[i], R.fps, t));
    where.textContent = mode === "heat" ? "Brighter means more time there, over the whole video."
      : mode === "shots" ? landings(show).length ? "Where shots landed, in the colour of who hit them. Filled is in, a ring is out, and a pale area means that it's too close to tell. This isn't a line call."
        : "No bounces were found."
      : lost.length ? `Position unknown now: ${lost.join(" and ")}`
      : "A ring instead of a dot means an estimated position." + (rough ? " The pale oval shows how far off it can be." : "");
  }

  /** The ball on the video, with its path in the last half second. Nothing is drawn while it is unknown. */
  function drawBall(t) {
    const [c, w, height] = sharp(over), B = R.ball;
    if (!showBall) return;
    // The browser shows a frame until the next one starts. The small shift stops rounding from picking the one before.
    const now = Math.min(B.xy.length - 1, Math.floor(t * B.fps + .01)), first = Math.max(0, now - Math.round(BALL_TRAIL * B.fps));
    c.strokeStyle = "#e6ff5a"; c.lineWidth = 2; c.lineCap = "round";
    for (let j = first + 1; j <= now; j++) {
      const a = B.xy[j - 1], b = B.xy[j];
      if (!a || !b) continue;
      c.globalAlpha = .15 + .75 * (j - first) / (now - first);
      c.beginPath(); c.moveTo(a[0] * w, a[1] * height); c.lineTo(b[0] * w, b[1] * height); c.stroke();
    }
    c.globalAlpha = 1;
    const p = B.xy[now];
    if (p) { c.beginPath(); c.arc(p[0] * w, p[1] * height, Math.max(6, w / 110), 0, 7); c.stroke(); }
  }

  /** One lane per player: solid where seen, pale where estimated, empty where unknown. Below them, the rallies. */
  function paintLanes(c, w) {
    const x = s => (s - from) / span * w, inside = s => s >= from && s <= from + span;
    R.players.forEach((p, i) => {
      const y = i * 22 + 4;
      c.globalAlpha = show[i] ? 1 : .25;
      c.fillStyle = "#e4e8e4"; c.fillRect(0, y, w, 16);
      for (let k = 0; k < w; k++) {
        const a = Math.floor((from + k / w * span) * R.fps), b = Math.max(a + 1, Math.floor((from + (k + 1) / w * span) * R.fps));
        let known = 0, seen = 0;
        for (let j = a; j < b; j++) if (p.xy[j]) { known++; seen += p.seen[j]; }
        if (known * 2 < b - a) continue;
        c.fillStyle = COLORS[i] + (seen * 2 >= known ? "" : "70");
        c.fillRect(k, y, 1, 16);
      }
    });
    const visible = R.shots.filter(s => inside(s.seconds));
    if (visible.length * 5 < w) for (const s of visible) { // closer together, the lines would hide everything
      c.globalAlpha = show[s.player] ? 1 : .25;
      c.fillStyle = "#1b2420"; c.fillRect(x(s.seconds) - 1, s.player * 22 + 8, 2, 8);
    }
    c.globalAlpha = 1;
    paintRallies(c, x, 46, 6);
    c.fillStyle = "#1b2420"; c.font = "12px system-ui";
    for (const s of session.change_ends.filter(inside)) {
      c.fillRect(x(s) - 1, 2, 2, 52); c.fillText("ends", Math.min(x(s) + 4, w - 28), 66);
    }
  }
  function paintRallies(c, x, y, height) {
    c.fillStyle = "#59645e";
    for (const r of rallies) c.fillRect(x(r.start), y, Math.max(1, x(r.end) - x(r.start)), height);
  }
  /** Draws again only when something other than the time changed: a long match has a lot to draw. */
  const still = h("canvas");
  let drawn = "";
  function drawLanes(t) {
    if (!dragging && (t < from || t > from + span)) scroll(t - span * .1);
    const [c, w, height] = sharp(lanes), key = [from, span, w, show, lanes.width].join();
    if (key !== drawn) {
      drawn = key;
      still.width = lanes.width; still.height = lanes.height;
      const d = still.getContext("2d");
      d.scale(lanes.width / w, lanes.height / height);
      paintLanes(d, w);
      range.textContent = span < length ? `${clock(from)} to ${clock(from + span)}` : "";
    }
    c.drawImage(still, 0, 0, w, height);
    c.fillStyle = "#1b2420";
    c.fillRect(Math.min(w - 3, Math.max(0, (t - from) / span * w)), 0, 3, 54);
    if (whole.hidden) return;
    const [o, ow, oh] = sharp(whole);
    o.fillStyle = "#e4e8e4"; o.fillRect(0, 0, ow, oh);
    o.fillStyle = "#fff"; o.fillRect(from / length * ow, 0, Math.max(6, span / length * ow), oh);
    paintRallies(o, s => s / length * ow, 5, oh - 10);
    o.strokeStyle = "#1b2420"; o.lineWidth = 2;
    o.strokeRect(Math.min(ow - 7, from / length * ow + 1), 1, Math.max(4, span / length * ow - 2), oh - 2);
  }

  function update(force) {
    const t = Math.min(video.currentTime, length - 1e-3);
    const key = [t, map.clientWidth, film.clientWidth, lanes.clientWidth, devicePixelRatio].join();
    if (!force && key === last) return;
    last = key;
    drawBall(t); drawMap(t); drawLanes(t);
    time.textContent = `${clock(t)} / ${clock(length)}`;
    const now = rallies.findLast(r => r.start - RUN_UP <= t + .05);
    which.textContent = !now ? "" : t <= now.end + .5 ? `Rally ${now.number} of ${rallies.length}` : `After rally ${now.number} of ${rallies.length}`;
    previous.disabled = !now; following.disabled = !rallies.some(r => r.start - RUN_UP > t + .05);
    lanes.setAttribute("aria-valuenow", Math.round(t));
    lanes.setAttribute("aria-valuetext", clock(t));
  }
  if (resume?.[0] === session.id) {
    const t = resume[1];
    video.addEventListener("loadedmetadata", () => seek(t), { once: true });
  }
  resume = null;
  const loop = () => { update(); frame = requestAnimationFrame(loop); };

  const setEnds = times => act(async () => {
    resume = [session.id, video.currentTime];
    await api("PATCH", path, { change_ends: times().sort((a, b) => a - b) });
    await api("POST", path + "/analysis");
    reload();
  });
  const ends = h("div", { class: "row" },
    h("button", { onclick: setEnds(() => [...session.change_ends, Math.round(video.currentTime * 10) / 10]) }, "Players changed ends here"),
    session.change_ends.map(s => h("span", { class: "chip small num" }, `Changed at ${clock(s)}`,
      h("button", { "aria-label": `Remove the change at ${clock(s)}`, onclick: setEnds(() => session.change_ends.filter(x => x !== s)) }, "Remove"))));

  const kmh = v => (v * 3.6).toFixed(1) + " km/h", share = v => Math.round(v * 100) + "%";
  const line = (title, f) => h("tr", {}, h("th", { scope: "row" }, title),
    R.players.map(p => h("td", { class: "num" }, p.stats.known ? f(p.stats) : "Unknown")));
  const again = act(async () => { await api("POST", path + "/analysis"); reload(); });
  /** The numbers and the list of shots. Made again after every correction. */
  function tables() {
    const K = R.kpis, any = K?.players.some(p => p.shots > 0);
    const none = v => v ?? "Not seen", of = (a, b) => b ? `${a} of ${b}` : null;
    const part = title => h("tr", {}, h("th", { colSpan: 3, scope: "rowgroup", class: "part" }, title));
    const playLine = (title, f) => h("tr", {}, h("th", { scope: "row" }, title), K.players.map(p => h("td", { class: "num" }, none(f(p)))));
    const clearIn = l => of(l.inside, l.inside + l.out);
    const stroke = (title, name) => playLine(title, p => {
      const l = p.strokes[name];
      return l ? `${l.shots}${clearIn(l) ? ` (${clearIn(l)} in)` : ""}` : "0";
    });
    const behind = m => Math.abs(m) < .05 ? "On the baseline" : `${Math.abs(m).toFixed(1)} m ${m > 0 ? "behind" : "inside"}`;
    const stats = h("table", { class: "stats" },
      h("thead", {}, h("tr", {}, h("td"), names.map((n, i) => h("th", { scope: "col" }, h("span", { class: `key p${i}` }), n)))),
      any && h("tbody", {}, part("Shots"),
        playLine("Shots found", p => String(p.shots)),
        playLine("Landed in", p => clearIn(p.landed)),
        stroke("Serves", "serve"), stroke("Forehands", "forehand"), stroke("Backhands", "backhand"),
        playLine("Deep shots", p => of(p.deep, p.depth_of)),
        playLine("Typical landing, before the baseline", p => p.depth === null ? null : p.depth.toFixed(1) + " m"),
        ["cross-court", "down the line", "middle"].map(d => playLine({ "cross-court": "Cross-court", "down the line": "Down the line", middle: "To the middle" }[d],
          p => of(p.directions[d], Object.values(p.directions).reduce((a, b) => a + b, 0)))),
        playLine("Typical hitting position", p => p.contact === null ? null : behind(p.contact)),
        playLine("Back near the middle in time", p => of(p.recovered, p.recovered_of))),
      h("tbody", {}, any && part("Movement"),
        any && playLine("Distance in a typical rally", p => p.rally_distance === null ? null : Math.round(p.rally_distance) + " m"),
        line("Distance", s => Math.round(s.distance) + " m"),
        line("Top speed", s => kmh(s.top_speed)),
        R.players[0].stats.sprints !== undefined && line("Sprints", s => String(s.sprints)),
        line("Average speed", s => kmh(s.average_speed)),
        Object.keys(R.players[0].stats.zones).map(z => line("Time: " + z, s => share(s.zones[z]))),
        line("Position known", s => share(s.known)),
        R.camera && line("Position can be off by", s => s.error.toFixed(1) + " m")));

    const tile = (title, value, more) => h("div", {}, h("dt", {}, title), h("dd", {}, h("b", { class: "num" }, value), more && h("span", { class: "small soft" }, more)));
    const Y = K?.rallies, typical = v => Number.isInteger(v) ? String(v) : v.toFixed(1);
    const summary = R.ball && !K ? h("p", { class: "hint" }, "This match was analysed before rallies and shots were measured. ", h("button", { onclick: again }, "Analyse again"))
      : Y?.count ? h("dl", { class: "summary" },
        tile("Rallies", String(Y.count), `${R.shots.length} shots found`),
        tile("Typical rally", `${typical(Y.shots)} ${Y.shots === 1 ? "shot" : "shots"}`, `${typical(Math.round(Y.seconds * 10) / 10)} seconds`),
        tile("Longest rally", `${Y.longest} ${Y.longest === 1 ? "shot" : "shots"}`),
        tile("Ball in play", share(Math.min(1, Y.play / length)), `${clock(Y.play)} of ${clock(length)}`),
        Y.shots_per_minute !== null && tile("Pace", `${Math.round(Y.shots_per_minute)} shots`, "per minute of play"))
      : null;

    const landed = Object.fromEntries(R.bounces.filter(b => b.shot !== null).map(b => [b.shot, b]));
    const editor = (s, i, row) => {
      const bounce = landed[i];
      const player = pick("Player", names.map((n, k) => [n, k]), s.player), stroke = pick("Stroke", STROKES.map(x => [word(x), x]), s.stroke);
      const call = bounce && pick("Landed", [...Object.entries(CALLS).map(([k, text]) => [text, k]), ["It didn't land there", ""]], bounce.call);
      const save = act(async () => {
        const fixes = [];
        if (Number(player.value) !== s.player || stroke.value !== s.stroke) fixes.push(hit(s.seconds, player.value, stroke.value));
        if (call && !call.value) fixes.push({ kind: "bounce", seconds: bounce.seconds, remove: true });
        else if (call && call.value !== bounce.call) fixes.push({ kind: "bounce", seconds: bounce.seconds, call: call.value,
          x: share1(bounce.x_px / session.video.size[0]), y: share1(bounce.y_px / session.video.size[1]) });
        if (fixes.length) await correct(fixes); else edit.replaceWith(row);
      });
      const edit = h("tr", { class: "edit" }, h("td", { colSpan: 5 }, h("div", { class: "row" },
        h("span", { class: "num" }, clock(s.seconds)), player, stroke, call ?? h("span", { class: "small soft" }, "Landing not seen"),
        h("button", { class: "main", onclick: save }, "Save"),
        h("button", { class: "danger", onclick: act(() => correct([{ kind: "hit", seconds: s.seconds, remove: true }])) }, "Not a shot"),
        h("button", { onclick: () => { edit.replaceWith(row); row.querySelector(".fix")?.focus(); } }, "Cancel"))));
      row.replaceWith(edit);
      seek(s.seconds);
      player.focus({ preventScroll: true });
    };
    const shotRow = (s, i) => {
      const row = h("tr", {},
        h("td", {}, h("button", { class: "link num", "aria-label": `Go to the shot at ${clock(s.seconds)}`, onclick: () => seek(s.seconds - 1) }, clock(s.seconds))),
        h("td", {}, h("span", { class: `key p${s.player}` }), names[s.player]),
        h("td", {}, word(s.stroke)),
        h("td", {}, landed[i] ? CALLS[landed[i].call] : "Not seen"),
        h("td", {}, h("button", { class: "link fix", "aria-label": `Correct the shot at ${clock(s.seconds)}`, onclick: () => editor(s, i, row) }, "Correct"),
          (s.corrected || landed[i]?.corrected) && !checkedAt(s.seconds) && h("span", { class: "small soft mark" }, "Corrected")));
      return row;
    };
    const checkedAt = t => R.checked?.some(c => c.start <= t && t <= c.end);
    const mark = r => {
      const right = r.shots.every(([s]) => checkedAt(s.seconds));
      const say = remove => act(() => correct([{ kind: "rally", seconds: r.start, until: r.end, remove }]));
      return h("div", { class: "row fix check" }, right
        ? [h("span", { class: "small soft" }, "You checked this rally."), h("button", { onclick: say(true) }, "Not checked")]
        : [h("button", { onclick: say(false) }, "This rally is right"), h("span", { class: "small soft" }, "Press this when every shot and landing is right and none is missing.")]);
    };
    /** The rows are made when someone opens the rally, because a long match has thousands of shots. */
    const rallyPart = r => {
      const fill = () => box.childElementCount > 1 || box.append(h("table", { class: "stats shots" },
        h("thead", {}, h("tr", {}, ["Time", "Player", "Stroke", "Landed"].map(t => h("th", { scope: "col" }, t)), h("td"))),
        h("tbody", {}, r.shots.map(([s, i]) => shotRow(s, i)))), mark(r));
      const box = h("details", { "data-middle": (r.start + r.end) / 2, ontoggle: () => box.open && fill() }, h("summary", {}, `Rally ${r.number}: ${r.shots.length} ${r.shots.length === 1 ? "shot" : "shots"}`,
        h("span", { class: "small soft num" }, ` from ${clock(r.start)} to ${clock(r.end)}`),
        r.shots.every(([s]) => checkedAt(s.seconds)) && h("span", { class: "small soft" }, ", checked")));
      if (rallies.length === 1 || opened.some(t => t >= r.start - .01 && t <= r.end + .01)) { fill(); box.open = true; }
      return box;
    };
    const shotList = R.shots.length ? h("div", { class: "numbers" },
      h("h2", {}, "Rallies"),
      h("div", { class: "scroll tall rallies", tabIndex: 0, role: "region", "aria-label": "Rallies" }, rallies.map(rallyPart)),
      h("p", { class: "small soft" }, "Shots, strokes and landings are found automatically, so some can be missing or wrong. ",
        "Press “Correct shots” below the video to put them right."),
      R.accuracy && accuracyTable(R.accuracy, `${R.checked.length} ${R.checked.length === 1 ? "rally" : "rallies"} of this match`)) : null;
    return { summary, stats, shotList };
  }
  const file = (n, text) => h("a", { href: `/api${path}/files/${n}`, download: "", onclick: () => { menu.open = false; } }, text);
  const fixesFile = file("corrections.json", "Your corrections (JSON)");
  const accuracyFile = file("accuracy.json", "Accuracy in checked rallies (JSON)");
  const menu = h("details", { class: "menu" }, h("summary", { class: "button" }, "Export"), h("div", {},
    file("positions.csv", "Positions (table)"), R.ball && file("ball.csv", "Ball (table)"), R.ball && file("shots.csv", "Shots (table)"),
    R.ball && file("bounces.csv", "Bounces (table)"), file("stats.json", "Movement (JSON)"), R.kpis && file("kpis.json", "Rallies and shots (JSON)"),
    file("heatmap.png", "Heatmap (picture)"), fixesFile, accuracyFile));

  /** Corrections. The server answers with the new shots and numbers, so only those are drawn again. */
  const summaryBox = h("div"), statsBox = h("div"), listBox = h("div", { class: "shotlist" }), jumps = h("div", { class: "row" }, previous, following, which);
  function redraw(at) {
    const list = listBox.querySelector(".rallies"), top = list?.scrollTop ?? 0;
    opened = [...listBox.querySelectorAll("details[open]")].map(d => Number(d.dataset.middle));
    if (at !== undefined) opened.push(at);
    rallies = findRallies(R);
    const T = tables();
    summaryBox.replaceChildren(T.summary ?? ""); statsBox.replaceChildren(T.stats); listBox.replaceChildren(T.shotList ?? "");
    const now = listBox.querySelector(".rallies");
    if (now) now.scrollTop = top;
    jumps.hidden = !rallies.length;
    undo.disabled = fixesFile.hidden = !R.corrections; accuracyFile.hidden = !R.accuracy;
    drawn = "";
    if (at !== undefined) update(true);
  }
  async function correct(fixes) {
    Object.assign(R, await api("POST", path + "/corrections", { fixes }));
    stop();
    redraw(fixes[0].seconds);
  }
  const undo = h("button", { onclick: async () => { // redraw decides whether it can be pressed again
    undo.disabled = true;
    try { Object.assign(R, await api("DELETE", path + "/corrections")); stop(); redraw(video.currentTime); } catch (e) { undo.disabled = false; notice(e.message); }
  } }, "Undo last correction");
  const step = n => { video.pause(); seek((Math.floor(video.currentTime * session.video.fps + .01) + n + .5) / session.video.fps); };
  const shotForm = h("div", { class: "row", hidden: true }), hint = h("p", { class: "small soft", role: "status" });
  const help = "Stop the video where something is missing, then add it here. In the list of rallies, “Correct” changes or removes a shot.";
  /** Back to choosing what to correct. */
  function stop() {
    shotForm.hidden = true; pointing = null; film.classList.remove("point"); choose.hidden = false; hint.textContent = help;
  }
  const cancel = () => h("button", { onclick: () => { stop(); choose.firstChild.focus(); } }, "Cancel");
  const addShot = h("button", { onclick: () => {
    video.pause();
    const last = R.shots.findLast(s => s.seconds < video.currentTime);
    const player = pick("Player", names.map((n, k) => [n, k]), last ? 1 - last.player : 0), stroke = pick("Stroke", STROKES.map(x => [word(x), x]), "forehand");
    shotForm.replaceChildren(player, stroke, h("button", { class: "main", onclick: act(() => correct([hit(video.currentTime, player.value, stroke.value)])) }, "Add shot"), cancel());
    choose.hidden = true; shotForm.hidden = false;
    hint.textContent = "Go to the picture in which the racket meets the ball. The shot is added at that moment.";
    player.focus();
  } }, "Add a missing shot");
  const addLanding = h("button", { onclick: () => {
    video.pause();
    pointing = (x, y) => correct([{ kind: "bounce", seconds: video.currentTime, x: share1(x), y: share1(y) }]).catch(e => notice(e.message));
    film.classList.add("point");
    shotForm.replaceChildren(cancel());
    choose.hidden = true; shotForm.hidden = false;
    hint.textContent = "Go to the picture in which the ball touches the ground, then click that spot on the video. It counts for the shot before it.";
  } }, "Mark a landing");
  const choose = h("div", { class: "row" }, addShot, addLanding, undo);
  const box = h("div", { class: "tools", hidden: true }, hint, choose, shotForm,
    h("div", { class: "row" }, h("button", { onclick: () => step(-1) }, "Previous picture"), h("button", { onclick: () => step(1) }, "Next picture")));
  const toggleTools = h("button", { "aria-pressed": "false", onclick: () => {
    box.hidden = !box.hidden;
    toggleTools.setAttribute("aria-pressed", String(!box.hidden));
    dash.classList.toggle("fixing", !box.hidden); // the list then stands beside the video
    if (box.hidden) { stop(); redraw(); } // also closes a row that was being changed
  } }, "Correct shots");
  // Results from before corrections existed lack what they need.
  const tools = R.corrections === undefined ? h("p", { class: "small soft" }, "To correct shots, analyse this match again first. ", h("button", { onclick: again }, "Analyse again"))
    : h("div", { class: "correct" }, toggleTools, box);
  stop();

  const outside = e => { if (!menu.contains(e.target)) menu.open = false; };
  menu.onkeydown = e => { if (e.key === "Escape" && menu.open) { menu.open = false; menu.firstChild.focus(); } };
  const spans = [600, 60, 10].filter(s => s * 1.5 < length).slice(0, 3);
  const zooms = spans.length > 0 && h("div", { class: "row" },
    choice("Timeline", [["All", length], ...spans.map(s => [s < 60 ? `${s} s` : `${s / 60} min`, s])], length, zoom), range);
  const dash = h("div", { class: "dash" },
    h("div", {}, film,
      h("div", { class: "play" },
        h("div", { class: "row" }, play, time,
          choice("Speed", [["0.25x", .25], ["0.5x", .5], ["1x", 1], ["2x", 2]], 1, v => { video.playbackRate = v; }),
          R.ball && h("label", { class: "check" },
            h("input", { type: "checkbox", checked: true, onchange: e => { showBall = e.target.checked; update(true); } }), "Show ball")),
        jumps,
        whole, lanes, zooms, ends, R.ball && R.kpis && tools)),
    h("div", { class: "side" }, map, where,
      choice("Map", [["Live", "live"], ["Heatmap", "heat"], ...(R.ball ? [["Shots", "shots"]] : [])], "live", v => { mode = v; update(true); }),
      choice("Players", [["Both", 2], ...names.map((n, i) => [n, i])], 2, v => { show = [v !== 1, v !== 0]; update(true); })),
    h("div", { class: "numbers" }, statsBox,
      h("p", { class: "small soft" }, "Distance and speed only count the time when the position is known. Top speed is held for one second, and a sprint is faster than 15 km/h.",
        Boolean(R.kpis) && " “4 of 6” means 4 out of the 6 that could be judged. Shots landing too close to a line or out of sight aren't counted. Serves are judged against the service box, and are left out of the other rows. A deep shot lands within 3 m of the baseline, and near the middle means within 1.5 m of the court's middle line. A hitting position is behind or inside the baseline. Typical is the middle value.",
        session.sport === "badminton" && " The shuttle, rallies and strokes can't be measured in badminton yet.",
        R.ball && ` The ball was found in ${share(R.ball.found)} of the pictures, and isn't drawn in the others.`)),
    listBox);
  return {
    el: h("div", {},
      h("div", { class: "top" }, h("h1", {}, session.name), h("div", { class: "row" },
        menu,
        h("button", { onclick: recalibrate }, "Mark court again"))),
      R.moved && h("p", { class: "hint moved" }, `The camera moved after ${clock(R.moved.seconds)}, so positions after that can be about ${R.moved.metres.toFixed(1)} m off. `
        + "Cut the video there, import the second part as a new match, and mark its court."),
      summaryBox,
      dash),
    ready: () => { redraw(); addEventListener("keydown", keys); addEventListener("pointerdown", outside); loop(); },
    leave: () => {
      cancelAnimationFrame(frame);
      removeEventListener("keydown", keys);
      removeEventListener("pointerdown", outside);
      video.removeAttribute("src"); video.load();
    },
  };
}
