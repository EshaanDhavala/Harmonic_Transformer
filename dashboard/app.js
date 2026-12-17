"use strict";
const D = window.DATA, $ = id => document.getElementById(id);
const state = { song: 0, step: 4, part: null, split: "val", timer: null };
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};
const pct = x => `${Math.round(100 * x)}%`;
const signed = x => (x >= 0 ? "+" : "\u2212") + Math.abs(x).toFixed(2);
const num = x => (x < 0 ? "\u2212" : "") + Math.abs(x).toFixed(2);

/* ---------- tooltip: hover, focus or tap anything with a data-tip ---------- */
const tip = $("tip");
function showTip(target, x, y) {
  tip.textContent = target.dataset.tip;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(x + 12, innerWidth - r.width - 8))}px`;
  tip.style.top = `${y + 18 + r.height > innerHeight ? y - r.height - 10 : y + 18}px`;
}
addEventListener("pointermove", e => {
  const t = e.target.closest?.("[data-tip]");
  t ? showTip(t, e.clientX, e.clientY) : (tip.hidden = true);
});
addEventListener("pointerdown", e => {
  const t = e.target.closest?.("[data-tip]");
  if (t) showTip(t, e.clientX, e.clientY);
});
addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

/* ---------- sound ---------- */
let audio;
const TONES = { maj: [0, 4, 7], 7: [0, 4, 7, 10], maj7: [0, 4, 7, 11], min: [0, 3, 7], min7: [0, 3, 7, 10],
                dim: [0, 3, 6], aug: [0, 4, 8], sus: [0, 5, 7], pow: [0, 7] };
function sound(chord, song) {
  if (!$("sound").checked || chord.degree === null) return;
  audio ??= new (window.AudioContext || window.webkitAudioContext)();
  audio.resume();
  const root = (song.tonic_pc + chord.degree) % 12, now = audio.currentTime;
  const notes = [36 + root, ...TONES[chord.family].map(t => 60 + (root + t) % 12)];
  for (const n of notes) {
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "triangle";
    o.frequency.value = 440 * 2 ** ((n - 69) / 12);
    g.gain.setValueAtTime(0, now);
    g.gain.linearRampToValueAtTime(0.09, now + 0.02);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.85);
    o.connect(g).connect(audio.destination);
    o.start(now);
    o.stop(now + 0.9);
  }
}

/* ---------- the song stepper ---------- */
const song = () => D.songs[state.song];
const heads = [...Array(D.model.layers)].flatMap((_, l) => [...Array(D.model.heads)].map((_, h) => `L${l}H${h}`));
const mlps = [...Array(D.model.layers)].map((_, l) => `MLP${l}`);
const isCadence = i => i > 0 && song().steps[i - 1].label === "authentic";

function attention() {            // weights over [start marker, chord 0, ..., current chord]
  const [, l, h] = state.part.match(/L(\d+)H(\d+)/);
  return song().attention[l][h][state.step + 1];
}

function drawStrip() {
  const s = song(), w = attention(), strip = $("strip");
  strip.replaceChildren(...s.chords.map((c, i) => {
    const b = el("button", { className: "chord" }, el("b", { textContent: c.name }), el("small", { textContent: c.raw.split(":")[0] }));
    const a = i <= state.step ? w[i + 1] : 0;
    if (i > state.step) b.classList.add("future");
    else if (a > 0.01) b.style.backgroundColor = `rgba(var(--tint), ${Math.min(1, a).toFixed(3)})`;
    if (a > 0.5) b.classList.add("heavy");
    if (i === state.step) { b.classList.add("now"); b.setAttribute("aria-current", "step"); }
    if (isCadence(i)) b.classList.add("cad");
    b.dataset.tip = `${c.raw} in ${s.tonic} = ${c.name}\n${c.section}` + (i <= state.step ? `\n${state.part} puts ${pct(w[i + 1])} of its attention here` : "\nnot visible to the model yet");
    b.onclick = () => go(i);
    return b;
  }));
  $("key").replaceChildren(
    el("span", { className: "swatch", style: "background: var(--model)" }), `attention from head ${state.part} (${pct(w[0])} is on the start marker)   `,
    el("span", { className: "swatch line", style: "background: var(--cadence); margin-left: 12px" }), "I reached from V   ",
    el("span", { className: "swatch", style: "border: 1px dashed var(--soft); margin-left: 12px" }), "not seen yet");
  $("where").textContent = `Chord ${state.step + 1} of ${s.chords.length}, key of ${s.tonic}`;
}

function drawGuess() {
  const step = song().steps[state.step], truth = song().chords[state.step + 1].name;
  const rows = step.top.map(([n, p, b]) => [n, p, b, n === truth]);
  if (!rows.some(r => r[3])) rows.push([truth, step.truth, step.truth_bigram, true]);
  const max = Math.max(...rows.flatMap(r => [r[1], r[2]]));
  const bar = (v, c) => el("div", { className: "hbar", style: `width:${100 * v / max}%;background:var(--${c})` });
  const t = el("table", { className: "guess" }, ...rows.map(([n, p, b, hit]) => {
    const r = el("tr", {}, el("td", {}, n, ...(hit ? [el("span", { className: "came", textContent: "came next" })] : [])),
      el("td", {}, el("div", { className: "pair" }, bar(p, "model"), bar(b, "other"))),
      el("td", { className: "pct" }, pct(p), el("br"), pct(b)));
    r.dataset.tip = `${n}\ntransformer ${(100 * p).toFixed(1)}%\nchord-pair counts ${(100 * b).toFixed(1)}%`;
    return r;
  }));
  $("guess").replaceChildren(el("p", { className: "legend" },
    el("span", {}, el("i", { className: "swatch", style: "background:var(--model)" }), "transformer"),
    el("span", {}, el("i", { className: "swatch", style: "background:var(--other)" }), "chord-pair counts (bigram)")), t);
}

function spark(value, max, color, text) {   // a bar from a centre line, for one table cell
  const x = 50 + 46 * Math.max(-1, Math.min(1, value / max)), svg = chartSvg(100, 14);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.append(shape("line", { x1: 50, x2: 50, y1: 0, y2: 14, stroke: "var(--soft)", "vector-effect": "non-scaling-stroke" }),
    shape("rect", { x: Math.min(50, x), y: 3, width: Math.abs(x - 50), height: 8, fill: `var(--${color})` }));
  const td = el("td", {}, svg);
  td.dataset.tip = text;
  return td;
}

function drawParts() {
  const step = song().steps[state.step], now = song().chords[state.step].name, next = song().chords[state.step + 1].name;
  const names = ["all heads", "all MLPs", ...heads, ...mlps];
  const lost = n => step.ld - step.ablated[n];
  const swap = step.swap, gap = swap ? swap.clean - swap.corrupt : 0, usable = swap && Math.abs(gap) >= 0.5;
  const back = n => (swap.patched[n] - swap.corrupt) / gap;
  const maxLost = Math.max(0.5, ...names.map(n => Math.abs(lost(n))));
  $("parts-note").textContent = `The score is how far ${next} (what came next) is ahead of ${step.rivals.join(", ")}: ${num(step.ld)} here. `
    + (usable ? `With ${now} swapped for ${swap.chord} it is ${num(swap.corrupt)}.` : "Swapping the current chord barely moves it here, so the last column is empty.");
  const head = el("tr", {}, el("th", { textContent: "Part" }), el("th", { textContent: "Score lost when removed" }),
    el("th", { textContent: `Share recovered when put back after the swap` }));
  const rows = names.map(n => {
    const isHead = n[0] === "L", total = n.startsWith("all"), color = isHead || n === "all heads" ? "model" : "other";
    const name = isHead ? el("button", { textContent: n, onclick: () => { state.part = n; draw(); } }) : el("span", { className: "fixed", textContent: n === "all MLPs" ? "all MLPs" : n });
    if (isHead) { name.setAttribute("aria-pressed", String(n === state.part)); name.dataset.tip = "Show where this head looks"; }
    const r = el("tr", { className: total ? "total" : "" }, el("td", { className: "name" }, name),
      spark(lost(n), maxLost, color, `Without ${n}: score ${num(step.ablated[n])}\n(${signed(-lost(n))})`),
      usable ? spark(back(n), 1, color, `${n} copied back: score ${num(swap.patched[n])}\n${pct(back(n))} of the gap recovered`) : el("td"));
    if (n === "all MLPs" || n === heads.at(-1)) r.classList.add("gap");
    return r;
  });
  $("parts").replaceChildren(el("table", { className: "parts" }, head, ...rows));
}

function draw() { drawStrip(); drawGuess(); drawParts(); }

function go(i, hear = true) {
  state.step = Math.max(0, Math.min(song().steps.length - 1, i));
  draw();
  if (hear) sound(song().chords[state.step], song());
}

function stop() { clearInterval(state.timer); state.timer = null; $("play").textContent = "Play"; }

function pickSong(i) {
  stop();
  state.song = i;
  const steps = song().steps;
  state.step = steps.findIndex(s => s.label === "authentic" && s.new);      // open on the first V to I
  if (state.step < 0) state.step = 0;
  [...$("songs").children].forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
  draw();
}

$("songs").append(...D.songs.map((s, i) => el("button", { onclick: () => pickSong(i) }, s.title.replace(/ \(.*/, ""), el("small", { textContent: `${s.artist}, ${s.year}` }))));
$("prev").onclick = () => { stop(); go(state.step - 1); };
$("next").onclick = () => { stop(); go(state.step + 1); };
$("jump").onclick = () => {
  stop();
  const s = song().steps, after = s.findIndex((t, i) => i > state.step && t.label === "authentic");
  go(after >= 0 ? after : s.findIndex(t => t.label === "authentic"));
};
$("play").onclick = () => {
  if (state.timer) return stop();
  if (state.step >= song().steps.length - 1) state.step = -1;
  $("play").textContent = "Stop";
  go(state.step + 1);
  state.timer = setInterval(() => state.step >= song().steps.length - 1 ? stop() : go(state.step + 1), 900);
};
addEventListener("keydown", e => {
  if (e.target.closest("input") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "ArrowRight") { stop(); go(state.step + 1); }
  if (e.key === "ArrowLeft") { stop(); go(state.step - 1); }
});

/* ---------- charts ---------- */
const shape = (tag, attrs, ...kids) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  n.append(...kids);
  return n;
};
const chartSvg = (w, h) => shape("svg", { viewBox: `0 0 ${w} ${h}` });

/* One row per group, dots along a shared axis. points: {x, low, high, color, square, hollow, tip} */
function dotRows(width, { rows, domain, ticks, format, axis, mark, markText }) {
  const left = width < 520 ? 104 : 190, right = 16, rowH = 34, top = mark === undefined ? 8 : 24, h = top + rows.length * rowH + 44;
  const X = v => left + (width - left - right) * (Math.max(domain[0], Math.min(domain[1], v)) - domain[0]) / (domain[1] - domain[0]);
  const svg = chartSvg(width, h), bottom = top + rows.length * rowH;
  for (const t of ticks) svg.append(shape("line", { x1: X(t), x2: X(t), y1: top, y2: bottom, stroke: t === 0 ? "var(--soft)" : "var(--grid)" }),
    shape("text", { x: X(t), y: bottom + 17, "text-anchor": "middle" }, format(t)));
  svg.append(shape("text", { x: width < 520 ? 0 : left, y: bottom + 37 }, axis));
  if (mark !== undefined) svg.append(shape("line", { x1: X(mark), x2: X(mark), y1: top - 4, y2: bottom, stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "4 4" }),
    shape("text", { x: X(mark) + (X(mark) > width * .6 ? -6 : 6), y: 14, "text-anchor": X(mark) > width * .6 ? "end" : "start" }, markText));
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    svg.append(shape("text", { x: 0, y: y + 4.5, class: r.strong ? "strong" : "" }, r.label));
    for (const p of r.points) {
      const g = shape("g", { "data-tip": p.tip }), dy = y + (p.dy || 0), fill = p.hollow ? "var(--surface)" : `var(--${p.color})`;
      if (p.low !== undefined) g.append(shape("line", { x1: X(p.low), x2: X(p.high), y1: dy, y2: dy, stroke: `var(--${p.color})`, "stroke-width": 2 }));
      g.append(p.square ? shape("rect", { x: X(p.x) - 5, y: dy - 5, width: 10, height: 10, fill, stroke: `var(--${p.hollow ? p.color : "surface"})`, "stroke-width": 1.5 })
        : shape("circle", { cx: X(p.x), cy: dy, r: 5.5, fill, stroke: `var(--${p.hollow ? p.color : "surface"})`, "stroke-width": 1.5 }),
        shape("circle", { cx: X(p.x), cy: dy, r: 12, fill: "transparent" }));
      svg.append(g);
    }
  });
  return svg;
}

function tableOf(header, rows) {
  return el("details", {}, el("summary", { textContent: "Show the numbers" }), el("div", { className: "scroll" },
    el("table", {}, el("tr", {}, ...header.map(h => el("th", { textContent: h }))), ...rows.map(r => el("tr", {}, ...r.map(c => el("td", { textContent: c })))))));
}
const legend = items => el("p", { className: "legend" }, ...items.map(([color, text, square]) =>
  el("span", {}, el("i", { className: "swatch", style: `background:var(--${color});border-radius:${square ? "2px" : "50%"}` }), text)));
const range = (d, f) => `${f(d.mean)} (${f(d.low)} to ${f(d.high)})`;
const pc = x => `${(100 * x).toFixed(0)}%`.replace("-", "\u2212");
const seeds = () => Object.keys(D.evidence.val.baseline_ld);

/* Each claim: a title and a sentence built from the saved numbers, then a chart and a table. */
const MODELS = { bigram: "bigram", trigram: "trigram", copy: "copy", "trigram + copy": "trigram + copy", "transformer (5 seeds)": "transformer" };
const SUBSETS = { all: "All chords", "move is new to the song": "New moves", "move heard earlier": "Moves heard earlier" };

const CLAIMS = [
  {
    title: "PLACEHOLDER model", text: () => "",
    legend: [["model", "moves heard earlier in the song"], ["other", "moves new to the song"]],
    chart(E, width) {
      return dotRows(width, {
        domain: [0, 1], ticks: [0, .25, .5, .75, 1], format: pc, axis: "top guess is right",
        rows: Object.entries(MODELS).map(([k, label]) => ({ label, strong: label === "transformer", points:
          [["move is new to the song", "other"], ["move heard earlier", "model"]].map(([s, color]) => ({
            x: E.models[k][s].accuracy, color, tip: `${label}, ${SUBSETS[s].toLowerCase()}\nright ${pc(E.models[k][s].accuracy)} of the time\nperplexity ${E.models[k][s].perplexity}` })) })) });
    },
    table: E => tableOf(["Model", ...Object.values(SUBSETS).flatMap(s => [`${s}: accuracy`, "perplexity"])],
      Object.entries(MODELS).map(([k, label]) => [label, ...Object.keys(SUBSETS).flatMap(s => [pc(E.models[k][s].accuracy), E.models[k][s].perplexity.toFixed(2)])])),
  },
  {
    title: "PLACEHOLDER heads", text: () => "",
    legend: [["cadence", "one head, at new V to I"], ["other", "the same head, at other new moves"]],
    chart(E, width) {
      const all = seeds().flatMap(s => Object.values(E.drop[s]).flatMap(d => [d.cadence_new.mean, d.control_new.mean].map(v => v / E.baseline_ld[s])));
      const low = Math.min(-.1, Math.floor(10 * Math.min(...all)) / 10), high = Math.max(.2, Math.ceil(10 * Math.max(...all)) / 10);
      const step = high - low > 1 ? .5 : high - low > .6 ? .2 : .1, ticks = [];
      for (let t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) ticks.push(Math.abs(t) < 1e-9 ? 0 : t);
      return dotRows(width, {
        domain: [low, high], ticks, format: pc, axis: "share of the score lost when the head is removed", mark: .1, markText: "pass mark, 10%",
        rows: seeds().map(s => ({ label: `Model ${+s + 1}`, points: ["control_new", "cadence_new"].flatMap(k => Object.entries(E.drop[s]).map(([n, d]) => ({
          x: d[k].mean / E.baseline_ld[s], dy: k === "cadence_new" ? -6 : 7, color: k === "cadence_new" ? "cadence" : "other",
          tip: `${n}, ${k === "cadence_new" ? "new V to I" : "other new moves"}\nloses ${range(d[k], num)} of ${num(E.baseline_ld[s])}\npasses ${Object.values(E.checks_passed[s][n]).filter(Boolean).length} of 6 checks` }))) })) });
    },
    table: E => tableOf(["Model", "Head", "Lost at new V to I", "Lost at other new moves", "Restored by patching", "Checks passed (of 6)"],
      seeds().flatMap(s => Object.entries(E.drop[s]).map(([n, d]) => [+s + 1, n, range(d.cadence_new, num), range(d.control_new, num), pc(E.patch[s][n].mean), Object.values(E.checks_passed[s][n]).filter(Boolean).length]))),
  },
  {
    title: "PLACEHOLDER mlp", text: () => "",
    legend: [["model", "all attention removed"], ["ink", "all MLPs removed", true]],
    chart(E, width) {
      return dotRows(width, {
        domain: [-.25, 1.25], ticks: [0, .25, .5, .75, 1, 1.25], format: pc, axis: "share of the score kept at new V to I", mark: .5, markText: "half kept",
        rows: seeds().map(s => ({ label: `Model ${+s + 1}`, points: [["all heads", "model", -5], ["all MLPs", "ink", 6]].map(([p, color, dy]) => {
          const d = E.kept[s][p].cadence_new;
          return { x: d.mean, low: d.low, high: d.high, color, dy, square: color === "ink", tip: `Without ${p === "all heads" ? "any attention" : "any MLP"}\nkeeps ${range(d, pc)}` };
        }) })) });
    },
    table: E => tableOf(["Model", "Kept without attention", "Kept without MLPs", "Attention patched back after swapping V", "MLPs patched back"],
      seeds().map(s => [+s + 1, range(E.kept[s]["all heads"].cadence_new, pc), range(E.kept[s]["all MLPs"].cadence_new, pc), range(E.patch[s]["all heads"], pc), range(E.patch[s]["all MLPs"], pc)])),
  },
  {
    title: "PLACEHOLDER copying", text: () => "",
    legend: [["model", "moves heard earlier in the song"], ["other", "moves new to the song"]],
    chart(E, width) {
      const have = seeds().filter(s => E.copy_cost[s]), top = Math.ceil(Math.max(...have.map(s => E.copy_cost[s].repeated.high)) * 2) / 2;
      const low = Math.min(0, Math.floor(Math.min(...have.map(s => E.copy_cost[s].new.low)) * 2) / 2), ticks = [];
      for (let t = low; t <= top; t += top - low > 3 ? 1 : .5) ticks.push(t);
      return dotRows(width, {
        domain: [low, top], ticks, format: num, axis: "log probability lost without the copying heads",
        rows: have.map(s => ({ label: `Model ${+s + 1}`, points: [["new", "other"], ["repeated", "model"]].map(([k, color]) => ({ x: E.copy_cost[s][k].mean, low: E.copy_cost[s][k].low, high: E.copy_cost[s][k].high, color,
          tip: `Copying heads: ${E.induction[s].join(", ")}\ncost at ${k === "new" ? "new moves" : "moves heard earlier"}: ${range(E.copy_cost[s][k], num)}` })) })) });
    },
    table: E => tableOf(["Model", "Copying heads", "Cost, moves heard earlier", "Cost, new moves", "Repeated V to I", "after changing earlier endings", "recovered by copying heads"],
      seeds().filter(s => E.copy_cost[s]).map(s => [+s + 1, E.induction[s].join(", "), range(E.copy_cost[s].repeated, num), range(E.copy_cost[s].new, num), num(E.history[s].clean.mean), num(E.history[s].corrupt.mean), pc(E.history[s].restored["induction heads"].mean)])),
  },
];

function drawClaims() {
  const E = D.evidence[state.split], open = [...document.querySelectorAll("#claims details")].map(d => d.open);
  $("claims").replaceChildren(...CLAIMS.map(c => el("article", { className: "claim" }, el("h3", { textContent: c.title }), el("p", { textContent: c.text(E) }), legend(c.legend), el("div", { className: "chart" }), c.table(E))));
  document.querySelectorAll("#claims .chart").forEach((box, i) => box.append(CLAIMS[i].chart(E, Math.max(300, box.clientWidth))));
  document.querySelectorAll("#claims details").forEach((d, i) => { d.open = !!open[i]; });
  $("split-note").textContent = state.split === "val" ? "Songs used to choose settings and develop the tests." : "Songs kept locked until everything was fixed, then used once.";
  document.querySelectorAll(".toggle button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.split === state.split)));
}
document.querySelectorAll(".toggle button").forEach(b => { b.onclick = () => { state.split = b.dataset.split; drawClaims(); }; });
let lastWidth = innerWidth;
addEventListener("resize", () => { if (innerWidth !== lastWidth) { lastWidth = innerWidth; drawClaims(); } });

state.part = heads[0];
pickSong(0);
drawClaims();
