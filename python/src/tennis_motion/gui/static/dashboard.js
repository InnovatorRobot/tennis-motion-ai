import { act, api, choice, clock, COLORS, drawCourt, h, HALF_H, HALF_W, sharp } from "./util.js";

let resume = null; // where the video was before a change of ends
const TRAIL = 2, BALL_TRAIL = .5; // seconds

/** Position at time t, between two measurements. Null when it is unknown. */
function positionAt(player, fps, t) {
  const i = Math.floor(t * fps), a = player.xy[i], b = player.xy[i + 1] ?? a;
  if (!a) return null;
  const k = t * fps - i;
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
}

/** Time spent per place, as a picture of the court area in one colour. */
function heatPicture(player, color) {
  const cell = 4, w = 2 * HALF_W * cell, hh = 2 * HALF_H * cell, r = 5, grid = new Float32Array(w * hh);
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
  const [court, R] = await Promise.all([api("GET", "/court"), api("GET", path + "/results")]);
  const length = R.players[0].xy.length / R.fps;
  const heat = R.players.map((p, i) => heatPicture(p, COLORS[i]));
  const rough = R.players.some(p => p.stats.error > .4);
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
  film.onclick = toggle;
  video.onplay = video.onpause = () => { play.textContent = video.paused ? "Play" : "Pause"; };

  const seek = t => { video.currentTime = Math.min(Math.max(0, t), Math.max(0, length - .05)); };
  const pick = e => { const r = lanes.getBoundingClientRect(); seek((e.clientX - r.left) / r.width * length); };
  lanes.onpointerdown = e => { lanes.setPointerCapture(e.pointerId); pick(e); };
  lanes.onpointermove = e => { if (e.buttons) pick(e); };
  const keys = e => {
    if (e.key === " " && e.target.closest?.("button, a, input, select")) return;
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
    const [c, w, height] = sharp(map, HALF_H / HALF_W);
    if (mode === "heat") heat.forEach((p, i) => { if (show[i]) c.drawImage(p, 0, 0, w, height); });
    const [at, s] = drawCourt(c, w, court.lines);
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

  /** One lane per player: solid where seen, pale where estimated, empty where unknown. */
  function drawLanes(t) {
    const [c, w] = sharp(lanes);
    R.players.forEach((p, i) => {
      const y = i * 22 + 4, n = p.xy.length;
      c.globalAlpha = show[i] ? 1 : .25;
      c.fillStyle = "#e4e8e4"; c.fillRect(0, y, w, 16);
      for (let x = 0; x < w; x++) {
        const a = Math.floor(x / w * n), b = Math.max(a + 1, Math.floor((x + 1) / w * n));
        let known = 0, seen = 0;
        for (let j = a; j < b; j++) if (p.xy[j]) { known++; seen += p.seen[j]; }
        if (known * 2 < b - a) continue;
        c.fillStyle = COLORS[i] + (seen * 2 >= known ? "" : "70");
        c.fillRect(x, y, 1, 16);
      }
      c.globalAlpha = 1;
    });
    for (const s of R.shots) { // a line for every shot
      c.globalAlpha = show[s.player] ? 1 : .25;
      c.fillStyle = "#1b2420"; c.fillRect(s.seconds / length * w - 1, s.player * 22 + 8, 2, 8);
    }
    c.globalAlpha = 1;
    c.fillStyle = "#1b2420"; c.font = "12px system-ui";
    for (const s of session.change_ends) {
      const x = s / length * w;
      c.fillRect(x - 1, 2, 2, 42); c.fillText("ends", Math.min(x + 4, w - 28), 56);
    }
    c.fillRect(Math.min(w - 3, t / length * w), 0, 3, 46);
  }

  function update(force) {
    const t = Math.min(video.currentTime, length - 1e-3);
    const key = [t, map.clientWidth, film.clientWidth, lanes.clientWidth, devicePixelRatio].join();
    if (!force && key === last) return;
    last = key;
    drawBall(t); drawMap(t); drawLanes(t);
    time.textContent = `${clock(t)} / ${clock(length)}`;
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
      stroke("Forehands", "forehand"), stroke("Backhands", "backhand"),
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

  const again = act(async () => { await api("POST", path + "/analysis"); reload(); });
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

  const word = s => s[0].toUpperCase() + s.slice(1);
  const landed = Object.fromEntries(R.bounces.filter(b => b.shot !== null).map(b => [b.shot, b]));
  const shotRow = (s, i) => h("tr", {},
    h("td", {}, h("button", { class: "link num", "aria-label": `Go to the shot at ${clock(s.seconds)}`, onclick: () => seek(s.seconds - 1) }, clock(s.seconds))),
    h("td", {}, h("span", { class: `key p${s.player}` }), names[s.player]),
    h("td", {}, word(s.stroke)),
    h("td", {}, landed[i] ? { in: "In", out: "Out", unclear: "Too close to tell" }[landed[i].call] : "Not seen"));
  const rallies = [...new Set(R.shots.map(s => s.rally))];
  const shotList = R.shots.length ? h("div", { class: "numbers" },
    h("h2", {}, "Shots"),
    h("div", { class: "scroll tall", tabIndex: 0, role: "region", "aria-label": "Shots" }, h("table", { class: "stats shots" },
      h("thead", {}, h("tr", {}, ["Time", "Player", "Stroke", "Landed"].map(t => h("th", { scope: "col" }, t)))),
      rallies.map(r => { // one body per rally
        const mine = R.shots.map((s, i) => [s, i]).filter(([s]) => s.rally === r);
        return h("tbody", {}, h("tr", {}, h("th", { colSpan: 4, scope: "rowgroup" }, `Rally ${r + 1}: ${mine.length} ${mine.length === 1 ? "shot" : "shots"}`)),
          mine.map(([s, i]) => shotRow(s, i)));
      }))),
    h("p", { class: "small soft" }, "Shots, strokes and landings are found automatically, so some can be missing or wrong.")) : null;
  const file = (n, text) => h("a", { class: "button", href: `/api${path}/files/${n}`, download: "" }, text);
  return {
    el: h("div", {},
      h("div", { class: "top" }, h("h1", {}, session.name), h("div", { class: "row" },
        file("positions.csv", "Export positions"), R.ball && file("ball.csv", "Export ball"), R.ball && file("shots.csv", "Export shots"), R.ball && file("bounces.csv", "Export bounces"), file("stats.json", "Export statistics"), file("heatmap.png", "Export heatmap"),
        h("button", { onclick: recalibrate }, "Mark court again"))),
      R.moved && h("p", { class: "hint moved" }, `The camera moved after ${clock(R.moved.seconds)}, so positions after that can be about ${R.moved.metres.toFixed(1)} m off. `
        + "Cut the video there, import the second part as a new match, and mark its court."),
      summary,
      h("div", { class: "dash" },
        h("div", {}, film,
          h("div", { class: "play" },
            h("div", { class: "row" }, play, time,
              choice("Speed", [["0.25x", .25], ["0.5x", .5], ["1x", 1], ["2x", 2]], 1, v => { video.playbackRate = v; }),
              R.ball && h("label", { class: "check" },
                h("input", { type: "checkbox", checked: true, onchange: e => { showBall = e.target.checked; update(true); } }), "Show ball")),
            lanes, ends)),
        h("div", { class: "side" }, map, where,
          choice("Map", [["Live", "live"], ["Heatmap", "heat"], ...(R.ball ? [["Shots", "shots"]] : [])], "live", v => { mode = v; update(true); }),
          choice("Players", [["Both", 2], ...names.map((n, i) => [n, i])], 2, v => { show = [v !== 1, v !== 0]; update(true); })),
        h("div", { class: "numbers" }, stats,
          h("p", { class: "small soft" }, "Distance and speed only count the time when the position is known. Top speed is held for one second, and a sprint is faster than 15 km/h.",
            any && " “4 of 6” means 4 out of the 6 that could be judged. Shots landing too close to a line or out of sight aren't counted, and neither are serves. A deep shot lands within 3 m of the baseline, and near the middle means within 1.5 m of the court's middle line. A hitting position is behind or inside the baseline. Typical is the middle value.",
            R.ball && ` The ball was found in ${share(R.ball.found)} of the pictures, and isn't drawn in the others.`)),
        shotList)),
    ready: () => { addEventListener("keydown", keys); loop(); },
    leave: () => {
      cancelAnimationFrame(frame);
      removeEventListener("keydown", keys);
      video.removeAttribute("src"); video.load();
    },
  };
}
