(function () {
"use strict";
const { MLP } = window.NN;
// Basics: (A) one neuron, (B) a neuron draws a line and learns it, (C) gradient descent on one weight.
const $ = (s) => document.querySelector(s);
const f2 = (v) => v.toFixed(2);
const par = (v) => (v < 0 ? `(${f2(v)})` : f2(v));
const sig = (z) => 1 / (1 + Math.exp(-z));
const ACTS = {
  sigmoid: { f: sig, d: "squashes any number into 0…1" },
  tanh: { f: Math.tanh, d: "squashes into −1…1" },
  relu: { f: (z) => Math.max(0, z), d: "zero for negative, identity for positive" },
  step: { f: (z) => (z > 0 ? 1 : 0), d: "hard on/off switch (the original perceptron)" },
};

const slider = (id, label, min, max, val, step = 0.1) =>
  `<label class="sl"><span>${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><b id="${id}-v">${(+val).toFixed(2)}</b></label>`;
function bind(ids, state, cb) {
  for (const id of ids) {
    const el = $("#" + id);
    el.oninput = () => { state[id.split("-")[1]] = +el.value; $("#" + id + "-v").textContent = (+el.value).toFixed(2); cb(); };
  }
}
function setSlider(id, v) { $("#" + id).value = v; $("#" + id + "-v").textContent = v.toFixed(2); }

function curve(f, [x0, x1], mark, { W = 340, H = 190, ymin, ymax, xlab = "z" } = {}) {
  const pts = Array.from({ length: 121 }, (_, i) => { const x = x0 + ((x1 - x0) * i) / 120; return [x, f(x)]; });
  ymin ??= Math.min(0, ...pts.map((p) => p[1])) - 0.1; ymax ??= Math.max(...pts.map((p) => p[1])) + 0.1;
  const X = (x) => 30 + ((x - x0) / (x1 - x0)) * (W - 40), Y = (y) => H - 22 - ((Math.max(ymin, Math.min(ymax, y)) - ymin) / (ymax - ymin)) * (H - 36);
  const zero = X(0), zy = Y(0);
  let s = `<svg class="plot2" viewBox="0 0 ${W} ${H}"><line x1="30" x2="${W - 10}" y1="${zy}" y2="${zy}" stroke="#3a4872"/><line x1="${zero}" x2="${zero}" y1="8" y2="${H - 22}" stroke="#3a4872"/>`;
  s += `<path d="${pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("")}" fill="none" stroke="#a78bfa" stroke-width="2.5"/>`;
  s += `<text x="${W - 10}" y="${H - 6}" text-anchor="end" class="lbl">${xlab}</text>`;
  if (mark) s += `<line x1="${X(mark[0])}" x2="${X(mark[0])}" y1="${Y(mark[1])}" y2="${zy}" stroke="#fb923c" stroke-dasharray="3"/><circle cx="${X(mark[0])}" cy="${Y(mark[1])}" r="6" fill="#fb923c"/>`;
  return { svg: s, X, Y, W, H };
}

// ---------------- A: one neuron ----------------
const A = { x1: 1, x2: 0.5, w1: 0.8, w2: -0.4, b: 0.2, act: "sigmoid" };
function initA() {
  $("#bs-a").innerHTML = `<div class="ctl">
    ${slider("a-x1", "input x₁", -2, 2, A.x1)}${slider("a-x2", "input x₂", -2, 2, A.x2)}
    ${slider("a-w1", "weight w₁", -2, 2, A.w1)}${slider("a-w2", "weight w₂", -2, 2, A.w2)}${slider("a-b", "bias b", -2, 2, A.b)}
    <label class="sl"><span>activation</span><select id="a-act">${Object.keys(ACTS).map((k) => `<option>${k}</option>`).join("")}</select></label></div>
    <div class="outA" id="a-out"></div>`;
  bind(["a-x1", "a-x2", "a-w1", "a-w2", "a-b"], A, drawA);
  $("#a-act").onchange = (e) => { A.act = e.target.value; drawA(); };
  drawA();
}
function drawA() {
  const z = A.w1 * A.x1 + A.w2 * A.x2 + A.b, a = ACTS[A.act].f(z);
  const wd = (w) => 1 + 4 * Math.min(1, Math.abs(w) / 2), col = (w) => (w >= 0 ? "#fb923c" : "#38bdf8");
  const diagram = `<svg class="plot2" viewBox="0 0 360 190">
    <line x1="60" y1="45" x2="210" y2="95" stroke="${col(A.w1)}" stroke-width="${wd(A.w1)}"/><line x1="60" y1="145" x2="210" y2="95" stroke="${col(A.w2)}" stroke-width="${wd(A.w2)}"/>
    <text x="118" y="56" class="lbl" fill="${col(A.w1)}">w₁=${f2(A.w1)}</text><text x="118" y="150" class="lbl">w₂=${f2(A.w2)}</text>
    <circle cx="48" cy="45" r="20" fill="#1a2340" stroke="#3a4872"/><text x="48" y="49" text-anchor="middle" class="val">${f2(A.x1)}</text><text x="48" y="20" text-anchor="middle" class="lbl">x₁</text>
    <circle cx="48" cy="145" r="20" fill="#1a2340" stroke="#3a4872"/><text x="48" y="149" text-anchor="middle" class="val">${f2(A.x2)}</text><text x="48" y="178" text-anchor="middle" class="lbl">x₂</text>
    <circle cx="230" cy="95" r="36" fill="#1a2340" stroke="#a78bfa" stroke-width="2.5"/><text x="230" y="90" text-anchor="middle" class="val">Σ + b</text><text x="230" y="106" text-anchor="middle" class="val">→ ${A.act}</text>
    <line x1="266" y1="95" x2="320" y2="95" stroke="#a78bfa" stroke-width="3"/><circle cx="332" cy="95" r="20" fill="rgba(251,146,60,${Math.min(1, Math.abs(a) / 1.5 + 0.1)})" stroke="#a78bfa"/><text x="332" y="99" text-anchor="middle" class="val">${f2(a)}</text>
    <text x="230" y="150" text-anchor="middle" class="lbl">bias b=${f2(A.b)}</text></svg>`;
  const c = curve(ACTS[A.act].f, [-5, 5], [Math.max(-5, Math.min(5, z)), a], { xlab: "z (weighted sum)" });
  $("#a-out").innerHTML = `<div>${diagram}</div><div>${c.svg}</svg><div class="muted small">${A.act}: ${ACTS[A.act].d}. Orange dot = this neuron's z and output.</div></div>
    <div class="math wide">z = w₁·x₁ + w₂·x₂ + b = ${par(A.w1)}·${par(A.x1)} + ${par(A.w2)}·${par(A.x2)} + ${par(A.b)} = <b>${f2(z)}</b><br>output = ${A.act}(${f2(z)}) = <b>${f2(a)}</b></div>`;
}

// ---------------- B: a neuron draws a line ----------------
const GATES = { AND: [0, 0, 0, 1], OR: [0, 1, 1, 1], NAND: [1, 1, 1, 0], XOR: [0, 1, 1, 0] };
const PTS = [[0, 0], [0, 1], [1, 0], [1, 1]];
const B = { gate: "AND", w1: 0.5, w2: 0.5, b: -0.7, steps: 0 };
const bOut = (x) => sig(B.w1 * x[0] + B.w2 * x[1] + B.b);
function initB() {
  $("#bs-b").innerHTML = `<div class="ctl">
    <label class="sl"><span>task</span><select id="b-gate">${Object.keys(GATES).map((k) => `<option>${k}</option>`).join("")}</select></label>
    ${slider("b-w1", "weight w₁", -8, 8, B.w1)}${slider("b-w2", "weight w₂", -8, 8, B.w2)}${slider("b-b", "bias b", -8, 8, B.b)}
    <div class="bar-row"><button id="b-step">Learn 1 step</button><button id="b-100">Learn 200 steps</button><button id="b-rand">Random weights</button></div></div>
    <div class="outB"><canvas id="b-cv" width="260" height="260"></canvas><div id="b-info"></div></div>`;
  bind(["b-w1", "b-w2", "b-b"], B, drawB);
  $("#b-gate").onchange = (e) => { B.gate = e.target.value; B.steps = 0; drawB(); };
  $("#b-step").onclick = () => { learnB(1); };
  $("#b-100").onclick = () => { learnB(200); };
  $("#b-rand").onclick = () => { for (const k of ["w1", "w2", "b"]) { B[k] = (Math.random() * 2 - 1) * 4; setSlider("b-" + k, B[k]); } B.steps = 0; drawB(); };
  drawB();
}
function learnB(n) {
  const y = GATES[B.gate];
  for (let s = 0; s < n; s++) {
    let g1 = 0, g2 = 0, gb = 0;
    PTS.forEach((x, i) => { const p = bOut(x), dz = (p - y[i]) * p * (1 - p); g1 += dz * x[0]; g2 += dz * x[1]; gb += dz; });
    B.w1 -= 2 * g1 / 4; B.w2 -= 2 * g2 / 4; B.b -= 2 * gb / 4; B.steps++;
  }
  for (const k of ["w1", "w2", "b"]) { B[k] = Math.max(-8, Math.min(8, B[k])); setSlider("b-" + k, B[k]); }
  drawB();
}
function drawB() {
  const c = $("#b-cv"), g = c.getContext("2d"), N = 52, cs = c.width / N, y = GATES[B.gate];
  const m = (v) => ((v + 0.5) / 2) * c.width; // data -0.5..1.5 -> px
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const p = bOut([(i / N) * 2 - 0.5, 1.5 - (j / N) * 2]);
    g.fillStyle = `rgba(${Math.round(56 + p * 195)},${Math.round(189 - p * 43)},${Math.round(248 - p * 188)},0.5)`;
    g.fillRect(i * cs, j * cs, cs + 0.5, cs + 0.5);
  }
  g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath();
  // decision line w1 x + w2 y + b = 0 across the canvas
  const pts = [];
  for (const x of [-0.5, 1.5]) if (Math.abs(B.w2) > 1e-6) pts.push([x, -(B.w1 * x + B.b) / B.w2]);
  if (Math.abs(B.w2) <= 1e-6 && Math.abs(B.w1) > 1e-6) { const x = -B.b / B.w1; pts.push([x, -0.5], [x, 1.5]); }
  if (pts.length === 2) { g.moveTo(m(pts[0][0]), m(1 - pts[0][1])); g.lineTo(m(pts[1][0]), m(1 - pts[1][1])); g.stroke(); }
  PTS.forEach((x, i) => {
    g.beginPath(); g.arc(m(x[0]), m(1 - x[1]), 11, 0, 7); g.fillStyle = y[i] ? "#fb923c" : "#38bdf8"; g.fill();
    g.lineWidth = 2; g.strokeStyle = "#0b1020"; g.stroke(); g.fillStyle = "#0b1020"; g.font = "bold 12px system-ui"; g.textAlign = "center"; g.fillText(y[i], m(x[0]), m(1 - x[1]) + 4);
  });
  const outs = PTS.map(bOut), ok = outs.filter((p, i) => (p > 0.5) === (y[i] === 1)).length;
  const loss = outs.reduce((s, p, i) => s + 0.5 * (p - y[i]) ** 2, 0) / 4;
  $("#b-info").innerHTML = `<table class="tbl"><tr><th>x₁</th><th>x₂</th><th>target</th><th>output</th><th></th></tr>${PTS.map((x, i) => `<tr><td>${x[0]}</td><td>${x[1]}</td><td>${y[i]}</td><td>${f2(outs[i])}</td><td>${(outs[i] > 0.5) === (y[i] === 1) ? "✓" : "✗"}</td></tr>`).join("")}</table>
    <p><b>${ok}/4 correct</b> · loss ${loss.toFixed(3)} · learning steps ${B.steps}</p>
    <div class="math">line: ${f2(B.w1)}·x₁ + ${f2(B.w2)}·x₂ + ${par(B.b)} = 0</div>
    <p class="note">${B.gate === "XOR" && ok < 4 ? "XOR: orange points are on opposite corners. No single straight line separates them, however long you train. This is why we need hidden layers (next tabs)." : "Neuron output &gt; 0.5 → orange side of the white line. Weights tilt the line, bias slides it."}</p>`;
}

// ---------------- C: gradient descent, one weight ----------------
const C = { x: 2, y: 3, w: -0.5, lr: 0.1, trail: [] };
const cL = (w) => (w * C.x - C.y) ** 2;
function initC() {
  $("#bs-c").innerHTML = `<div class="ctl">
    ${slider("c-w", "weight w", -1, 4, C.w, 0.05)}${slider("c-lr", "learning rate η", 0.01, 0.6, C.lr, 0.01)}
    <div class="bar-row"><button id="c-step" class="primary">Gradient step</button><button id="c-reset">Reset</button></div></div>
    <div class="outB"><div id="c-plot"></div><div id="c-info"></div></div>`;
  bind(["c-w", "c-lr"], C, () => { C.trail = []; drawC(); });
  $("#c-step").onclick = () => { C.trail.push(C.w); C.w -= C.lr * 2 * C.x * (C.w * C.x - C.y); setSlider("c-w", Math.max(-1, Math.min(4, C.w))); drawC(); };
  $("#c-reset").onclick = () => { C.w = -0.5; C.trail = []; setSlider("c-w", C.w); drawC(); };
  drawC();
}
function drawC() {
  const w = C.w, L = cL(w), slope = 2 * C.x * (w * C.x - C.y);
  const cv = curve(cL, [-1, 4], [Math.max(-1, Math.min(4, w)), Math.min(L, 26)], { ymin: -1, ymax: 27, xlab: "w", W: 400, H: 230 });
  let s = cv.svg;
  const t0 = Math.max(-1, w - 0.7), t1 = Math.min(4, w + 0.7);
  s += `<line x1="${cv.X(t0)}" y1="${cv.Y(L + slope * (t0 - w))}" x2="${cv.X(t1)}" y2="${cv.Y(L + slope * (t1 - w))}" stroke="#34d399" stroke-width="2"/>`;
  for (const p of C.trail) s += `<circle cx="${cv.X(Math.max(-1, Math.min(4, p)))}" cy="${cv.Y(Math.min(26, cL(p)))}" r="3.5" fill="#8b97b5"/>`;
  s += `<text x="40" y="20" class="lbl">loss L(w)</text></svg>`;
  const nw = w - C.lr * slope, diverging = Math.abs(w) > 6 || L > 200;
  $("#c-plot").innerHTML = s;
  $("#c-info").innerHTML = `<div class="math">model: ŷ = w·x, one example x = ${C.x}, y = ${C.y}<br>loss: L = (ŷ − y)² = (${f2(w)}·${C.x} − ${C.y})² = <b>${f2(L)}</b><br>
    slope: dL/dw = 2·x·(ŷ − y) = <b>${f2(slope)}</b> <span class="muted">(green tangent)</span><br>
    step: w ← w − η·slope = ${f2(w)} − ${C.lr.toFixed(2)}·${par(slope)} = <b>${f2(nw)}</b></div>
    <p class="note">${diverging ? "<b class='warn'>Diverging!</b> η is too large: each step overshoots the valley and lands higher up the other side. (Here that happens for η &gt; 0.25.)" : "The slope says which way is uphill, so we step the other way. Steep → big step, flat near the bottom → tiny steps. Try η = 0.01 (slow), 0.1 (good), 0.3 (blows up). The best w is 1.5 since 1.5·2 = 3."}</p>
    <p class="note">This is <b>all</b> learning is. A real network has millions of weights; <i>backpropagation</i> (next tab) is just an efficient way to get the slope for every weight at once.</p>`;
}

// ---------------- L: loss = how wrong are we? ----------------
const LP = [[-2, -1.6], [-1, -0.5], [0, 0.5], [1, 0.9], [2, 2.6]];
const LS = { w: 0.2, b: -1.0 };
function initL() {
  $("#bs-l").innerHTML = `<div class="ctl">${slider("l-w", "slope w", -1, 3, LS.w, 0.05)}${slider("l-b", "intercept b", -3, 3, LS.b, 0.05)}
    <div class="bar-row"><button id="l-step">Gradient step</button><button id="l-50">50 steps</button></div></div>
    <div class="outB"><div id="l-plot"></div><div id="l-info"></div></div>`;
  bind(["l-w", "l-b"], LS, drawL);
  const step = (n) => { for (let k = 0; k < n; k++) { let gw = 0, gb = 0; for (const [x, y] of LP) { const e = LS.w * x + LS.b - y; gw += 2 * e * x / LP.length; gb += 2 * e / LP.length; } LS.w -= 0.1 * gw; LS.b -= 0.1 * gb; } setSlider("l-w", LS.w); setSlider("l-b", LS.b); drawL(); };
  $("#l-step").onclick = () => step(1); $("#l-50").onclick = () => step(50);
  drawL();
}
function drawL() {
  const W = 380, H = 240, X = (x) => 30 + ((x + 3) / 6) * (W - 40), Y = (y) => H - 20 - ((y + 3) / 6) * (H - 34);
  let s = `<svg class="plot2" viewBox="0 0 ${W} ${H}"><line x1="30" x2="${W - 10}" y1="${Y(0)}" y2="${Y(0)}" stroke="#3a4872"/><line x1="${X(0)}" x2="${X(0)}" y1="8" y2="${H - 20}" stroke="#3a4872"/>`;
  s += `<line x1="${X(-3)}" y1="${Y(-3 * LS.w + LS.b)}" x2="${X(3)}" y2="${Y(3 * LS.w + LS.b)}" stroke="#a78bfa" stroke-width="2.5"/>`;
  let tot = 0, rows = "";
  for (const [x, y] of LP) {
    const p = LS.w * x + LS.b, e = p - y; tot += e * e;
    s += `<line x1="${X(x)}" x2="${X(x)}" y1="${Y(y)}" y2="${Y(p)}" stroke="#f43f5e" stroke-width="3"/><circle cx="${X(x)}" cy="${Y(y)}" r="6" fill="#fb923c"/>`;
    rows += `<tr><td>${x}</td><td>${y}</td><td>${f2(p)}</td><td>${f2(e)}</td><td>${f2(e * e)}</td></tr>`;
  }
  $("#l-plot").innerHTML = s + `</svg><div class="muted small">orange = data, purple = model's guess, red = error</div>`;
  $("#l-info").innerHTML = `<table class="tbl"><tr><th>x</th><th>truth y</th><th>guess ŷ</th><th>error ŷ−y</th><th>error²</th></tr>${rows}</table>
    <div class="math">loss = mean of error² = <b>${f2(tot / LP.length)}</b></div>
    <p class="note">The <b>loss</b> boils “how wrong is the model?” down to one number. Squaring makes every error positive and punishes big misses extra. Move the sliders to shrink the red bars: you're doing by hand what training does automatically. Gradient step moves w and b downhill, as in D.</p>`;
}

// ---------------- E: hidden layer solves XOR ----------------
const XN = { net: new MLP([2, 2, 1], "sigmoid", 7), steps: 0 };
const XOR_Y = [0, 1, 1, 0];
const XP = [["h1·w₁", 1, 0, 0], ["h1·w₂", 1, 0, 1], ["h1 bias", 1, 0, "b"], ["h2·w₁", 1, 1, 0], ["h2·w₂", 1, 1, 1], ["h2 bias", 1, 1, "b"], ["out·h1", 2, 0, 0], ["out·h2", 2, 0, 1], ["out bias", 2, 0, "b"]];
const xGet = ([, l, j, i]) => (i === "b" ? XN.net.b[l][j] : XN.net.W[l][j][i]);
const xSet = ([, l, j, i], v) => { if (i === "b") XN.net.b[l][j] = v; else XN.net.W[l][j][i] = v; };
function initX() {
  $("#bs-x").innerHTML = `<div class="ctl">${XP.map((p, k) => slider("x-" + k, p[0], -10, 10, xGet(p))).join("")}</div>
    <div class="bar-row"><button id="x-sol">Show a hand-made solution</button><button id="x-learn">Learn 1000 steps</button><button id="x-rand">Random weights</button></div>
    <div class="outB" style="margin-top:10px"><figure><canvas id="x-h0" width="200" height="200"></canvas><figcaption>hidden neuron 1 sees the inputs</figcaption></figure>
    <figure><canvas id="x-h1" width="200" height="200"></canvas><figcaption>hidden neuron 2 sees the inputs</figcaption></figure>
    <figure><canvas id="x-out" width="200" height="200"></canvas><figcaption>output neuron: combines the two hidden neurons</figcaption></figure><div id="x-info" style="flex:1;min-width:240px"></div></div>`;
  XP.forEach((p, k) => { $("#x-" + k).oninput = (e) => { xSet(p, +e.target.value); $("#x-" + k + "-v").textContent = (+e.target.value).toFixed(2); XN.steps = 0; drawX(); }; });
  const sync = () => XP.forEach((p, k) => setSlider("x-" + k, Math.max(-10, Math.min(10, xGet(p)))));
  $("#x-sol").onclick = () => { [6, 6, -3, -6, -6, 9, 6, 6, -9].forEach((v, k) => xSet(XP[k], v)); XN.steps = 0; sync(); drawX(); };
  $("#x-rand").onclick = () => { XN.net = new MLP([2, 2, 1], "sigmoid", (Math.random() * 1e6) | 0); XN.steps = 0; sync(); drawX(); };
  $("#x-learn").onclick = () => {
    const data = [[0, 0], [0, 1], [1, 0], [1, 1]].map((x, i) => ({ x, y: XOR_Y[i] }));
    for (let k = 0; k < 1000; k++) { const g = XN.net.batchGrad(data); XN.net.apply(g.gW, g.gb, 2); XN.steps++; }
    sync(); drawX();
  };
  drawX();
}
function xRegion(id, fn, pts) {
  const c = $(id), g = c.getContext("2d"), N = 40, cs = c.width / N, m = (v) => ((v + 0.5) / 2) * c.width;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const p = fn((i / N) * 2 - 0.5, 1.5 - (j / N) * 2);
    g.fillStyle = `rgba(${Math.round(56 + p * 195)},${Math.round(189 - p * 43)},${Math.round(248 - p * 188)},0.55)`; g.fillRect(i * cs, j * cs, cs + 0.5, cs + 0.5);
  }
  pts.forEach(([x, y, t]) => { g.beginPath(); g.arc(m(x), m(1 - y), 8, 0, 7); g.fillStyle = t ? "#fb923c" : "#38bdf8"; g.fill(); g.lineWidth = 2; g.strokeStyle = "#0b1020"; g.stroke(); });
}
function drawX() {
  const n = XN.net, pts = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const hid = (x, y) => [0, 1].map((j) => sig(n.W[1][j][0] * x + n.W[1][j][1] * y + n.b[1][j]));
  const out = (x, y) => { const h = hid(x, y); return sig(n.W[2][0][0] * h[0] + n.W[2][0][1] * h[1] + n.b[2][0]); };
  const lab = pts.map(([x, y], i) => [x, y, XOR_Y[i]]);
  xRegion("#x-h0", (x, y) => hid(x, y)[0], lab); xRegion("#x-h1", (x, y) => hid(x, y)[1], lab); xRegion("#x-out", out, lab);
  const outs = pts.map(([x, y]) => out(x, y)), ok = outs.filter((p, i) => (p > 0.5) === (XOR_Y[i] === 1)).length;
  $("#x-info").innerHTML = `<table class="tbl"><tr><th>x₁</th><th>x₂</th><th>h1</th><th>h2</th><th>out</th><th>target</th></tr>${pts.map(([x, y], i) => { const h = hid(x, y); return `<tr><td>${x}</td><td>${y}</td><td>${f2(h[0])}</td><td>${f2(h[1])}</td><td>${f2(outs[i])}</td><td>${XOR_Y[i]}</td></tr>`; }).join("")}</table>
    <p><b>${ok}/4 correct</b>${XN.steps ? ` · ${XN.steps} learning steps` : ""}</p>
    <p class="note">One line can't do XOR, but two neurons each draw a line, and a third neuron combines them. The hand-made solution: h1 ≈ OR, h2 ≈ NAND, output = h1 AND h2. A hidden layer <b>bends the space</b> so the problem becomes separable. “Learn” finds a solution with backprop (from some random starts it gets stuck: press Random and retry, which is a real thing in deep learning too).</p>`;
}

// ---------------- F: softmax + cross-entropy ----------------
const FN = ["cat", "dog", "bird"], FS = { z: [2.0, 1.0, -1.0], target: 0 };
const fSoft = () => { const m = Math.max(...FS.z), e = FS.z.map((v) => Math.exp(v - m)), s = e.reduce((a, c) => a + c, 0); return e.map((v) => v / s); };
function initF() {
  $("#bs-f").innerHTML = `<div class="ctl">${FS.z.map((v, i) => slider("f-" + i, "score: " + FN[i], -5, 5, v)).join("")}
    <label class="sl"><span>true answer</span><select id="f-t">${FN.map((n, i) => `<option value="${i}">${n}</option>`).join("")}</select></label>
    <div class="bar-row"><button id="f-step">Learn 1 step</button><button id="f-reset">Reset</button></div></div><div id="f-out"></div>`;
  const sync = () => FS.z.forEach((v, i) => setSlider("f-" + i, Math.max(-5, Math.min(5, v))));
  FS.z.forEach((_, i) => { const el = $("#f-" + i); el.oninput = () => { FS.z[i] = +el.value; $("#f-" + i + "-v").textContent = (+el.value).toFixed(2); drawF(); }; });
  $("#f-t").onchange = (e) => { FS.target = +e.target.value; drawF(); };
  $("#f-step").onclick = () => { const p = fSoft(); FS.z = FS.z.map((v, i) => v - 0.8 * (p[i] - (i === FS.target ? 1 : 0))); sync(); drawF(); };
  $("#f-reset").onclick = () => { FS.z = [2, 1, -1]; sync(); drawF(); };
  drawF();
}
function drawF() {
  const p = fSoft(), t = FS.target, loss = -Math.log(Math.max(p[t], 1e-12));
  const rows = FN.map((n, i) => {
    const g = p[i] - (i === t ? 1 : 0);
    return `<tr class="${i === t ? "tgt" : ""}"><td>${n}${i === t ? " ✓" : ""}</td><td>${f2(FS.z[i])}</td><td><div class="bar"><i style="width:${(p[i] * 100).toFixed(1)}%"></i></div> ${(p[i] * 100).toFixed(1)}%</td>
      <td style="color:${g < 0 ? "#34d399" : "#f43f5e"}">${g > 0 ? "+" : ""}${g.toFixed(3)} ${g < 0 ? "(raise this score)" : "(lower this score)"}</td></tr>`;
  }).join("");
  $("#f-out").innerHTML = `<div class="scroll"><table class="tbl"><tr><th>class</th><th>score (logit)</th><th>softmax probability</th><th>gradient p − y</th></tr>${rows}</table></div>
    <div class="math">p = softmax(scores) = e<sup>score</sup> / Σ e<sup>score</sup><br>loss = −log(p<sub>${FN[t]}</sub>) = −log(${f2(p[t])}) = <b>${f2(loss)}</b></div>
    <p class="note">${p[t] < 0.1 ? "<b class='warn'>Confidently wrong:</b> the model gave the true answer only " + (p[t] * 100).toFixed(1) + "% so the loss is large. " : ""}Cross-entropy only looks at the probability given to the right answer: certain and right → loss ≈ 0; certain and wrong → loss shoots up. Its gradient is beautifully simple, <b>p − y</b> (probability minus 1 for the true class, 0 for the others), and it does <i>not</i> fade when the model is confidently wrong, unlike squared error with a sigmoid. Tabs 1–3 used squared error to keep things small; <b>language models use exactly this</b>: softmax over the whole vocabulary, cross-entropy against the real next token.</p>`;
}


function initBasics() { initA(); initB(); initL(); initC(); initX(); initF(); }

(window.VNN = window.VNN || {}).initBasics = initBasics;
})();
