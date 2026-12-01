// Tab 4: train a tiny GPT-style language model in the browser.
// Contains a small matrix autograd engine (every op knows its own backward pass), the model,
// Adam, two toy tasks, and the UI. window.LMCORE exposes the engine for testing.
(function () {
"use strict";
const { rng } = window.NN;
const $ = (s) => document.querySelector(s);

// =====================================================================================
// Autograd on matrices: each op creates an output node and remembers how to push the
// gradient back to its inputs (the chain rule, one op at a time).
// =====================================================================================
class M {
  constructor(r, c) { this.r = r; this.c = c; this.d = new Float64Array(r * c); this.g = new Float64Array(r * c); this.prev = []; this.back = null; }
}
const node = (r, c, prev) => { const o = new M(r, c); o.prev = prev; return o; };

function matmul(a, b) {
  const o = node(a.r, b.c, [a, b]), r = a.r, k = a.c, c = b.c, A = a.d, B = b.d, O = o.d;
  for (let i = 0; i < r; i++) for (let p = 0; p < k; p++) { const x = A[i * k + p]; for (let j = 0; j < c; j++) O[i * c + j] += x * B[p * c + j]; }
  o.back = () => {
    const G = o.g, ga = a.g, gb = b.g;
    for (let i = 0; i < r; i++) for (let p = 0; p < k; p++) {
      let s = 0; const x = A[i * k + p];
      for (let j = 0; j < c; j++) { const g = G[i * c + j]; s += g * B[p * c + j]; gb[p * c + j] += x * g; }
      ga[i * k + p] += s;
    }
  };
  return o;
}
function add(a, b) {
  const o = node(a.r, a.c, [a, b]);
  for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] + b.d[i];
  o.back = () => { for (let i = 0; i < o.g.length; i++) { a.g[i] += o.g[i]; b.g[i] += o.g[i]; } };
  return o;
}
function addRow(a, b) { // b is 1 x c, broadcast over rows (bias)
  const o = node(a.r, a.c, [a, b]);
  for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) o.d[i * a.c + j] = a.d[i * a.c + j] + b.d[j];
  o.back = () => { for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) { const g = o.g[i * a.c + j]; a.g[i * a.c + j] += g; b.g[j] += g; } };
  return o;
}
function relu(a) {
  const o = node(a.r, a.c, [a]);
  for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] > 0 ? a.d[i] : 0;
  o.back = () => { for (let i = 0; i < o.g.length; i++) if (a.d[i] > 0) a.g[i] += o.g[i]; };
  return o;
}
function scale(a, s) {
  const o = node(a.r, a.c, [a]);
  for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] * s;
  o.back = () => { for (let i = 0; i < o.g.length; i++) a.g[i] += s * o.g[i]; };
  return o;
}
function transpose(a) {
  const o = node(a.c, a.r, [a]);
  for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) o.d[j * a.r + i] = a.d[i * a.c + j];
  o.back = () => { for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) a.g[i * a.c + j] += o.g[j * a.r + i]; };
  return o;
}
function softmaxRows(a, causal) { // causal: row i may only see columns 0..i
  const o = node(a.r, a.c, [a]), n = a.c;
  for (let i = 0; i < a.r; i++) {
    const lim = causal ? i + 1 : n;
    let mx = -Infinity; for (let j = 0; j < lim; j++) mx = Math.max(mx, a.d[i * n + j]);
    let s = 0; for (let j = 0; j < lim; j++) { const e = Math.exp(a.d[i * n + j] - mx); o.d[i * n + j] = e; s += e; }
    for (let j = 0; j < lim; j++) o.d[i * n + j] /= s;
  }
  o.back = () => {
    for (let i = 0; i < a.r; i++) {
      const lim = causal ? i + 1 : n; let dot = 0;
      for (let j = 0; j < lim; j++) dot += o.d[i * n + j] * o.g[i * n + j];
      for (let j = 0; j < lim; j++) a.g[i * n + j] += o.d[i * n + j] * (o.g[i * n + j] - dot);
    }
  };
  return o;
}
function gather(E, ids) { // embedding lookup: pick rows of E
  const c = E.c, o = node(ids.length, c, [E]);
  ids.forEach((id, i) => { for (let j = 0; j < c; j++) o.d[i * c + j] = E.d[id * c + j]; });
  o.back = () => { ids.forEach((id, i) => { for (let j = 0; j < c; j++) E.g[id * c + j] += o.g[i * c + j]; }); };
  return o;
}
function layerNorm(a) { // per-row normalisation to mean 0, variance 1 (no learned scale/shift)
  const o = node(a.r, a.c, [a]), n = a.c, inv = new Float64Array(a.r);
  for (let i = 0; i < a.r; i++) {
    let mu = 0; for (let j = 0; j < n; j++) mu += a.d[i * n + j]; mu /= n;
    let va = 0; for (let j = 0; j < n; j++) va += (a.d[i * n + j] - mu) ** 2; va /= n;
    inv[i] = 1 / Math.sqrt(va + 1e-5);
    for (let j = 0; j < n; j++) o.d[i * n + j] = (a.d[i * n + j] - mu) * inv[i];
  }
  o.back = () => {
    for (let i = 0; i < a.r; i++) {
      let mg = 0, mgx = 0;
      for (let j = 0; j < n; j++) { mg += o.g[i * n + j]; mgx += o.g[i * n + j] * o.d[i * n + j]; }
      mg /= n; mgx /= n;
      for (let j = 0; j < n; j++) a.g[i * n + j] += inv[i] * (o.g[i * n + j] - mg - o.d[i * n + j] * mgx);
    }
  };
  return o;
}
function hcat(list) {
  const r = list[0].r, o = node(r, list.reduce((s, m) => s + m.c, 0), list);
  for (let i = 0; i < r; i++) { let off = 0; for (const m of list) { for (let j = 0; j < m.c; j++) o.d[i * o.c + off + j] = m.d[i * m.c + j]; off += m.c; } }
  o.back = () => { for (let i = 0; i < r; i++) { let off = 0; for (const m of list) { for (let j = 0; j < m.c; j++) m.g[i * m.c + j] += o.g[i * o.c + off + j]; off += m.c; } } };
  return o;
}
// Mean cross-entropy of softmax(logits) against integer targets. Gradient wrt logits is (p - onehot)/rows.
function crossEntropy(logits, targets) {
  const o = node(1, 1, [logits]), R = logits.r, n = logits.c, P = new Float64Array(R * n);
  let loss = 0;
  for (let i = 0; i < R; i++) {
    let mx = -Infinity; for (let j = 0; j < n; j++) mx = Math.max(mx, logits.d[i * n + j]);
    let s = 0; for (let j = 0; j < n; j++) { P[i * n + j] = Math.exp(logits.d[i * n + j] - mx); s += P[i * n + j]; }
    for (let j = 0; j < n; j++) P[i * n + j] /= s;
    loss -= Math.log(Math.max(P[i * n + targets[i]], 1e-12));
  }
  o.d[0] = loss / R;
  o.back = () => {
    const k = o.g[0] / R;
    for (let i = 0; i < R; i++) for (let j = 0; j < n; j++) logits.g[i * n + j] += k * (P[i * n + j] - (j === targets[i] ? 1 : 0));
  };
  return o;
}
function backward(loss, seed = 1) {
  const topo = [], seen = new Set();
  const visit = (n) => { if (seen.has(n)) return; seen.add(n); n.prev.forEach(visit); topo.push(n); };
  visit(loss);
  loss.g[0] = seed;
  for (let i = topo.length - 1; i >= 0; i--) if (topo[i].back) topo[i].back();
}

// =====================================================================================
// The model: embeddings + learned positions -> [LN -> multi-head causal attention -> +] -> [LN -> FFN -> +] -> LN -> logits
// =====================================================================================
function makeModel({ V, T, d = 16, H = 2, dff = 32, seed = 1 }) {
  const r = rng(seed), dh = d / H, params = [];
  const P = (rows, cols, std) => { const m = new M(rows, cols); for (let i = 0; i < m.d.length; i++) m.d[i] = r.gauss() * std; m.m = new Float64Array(m.d.length); m.v = new Float64Array(m.d.length); params.push(m); return m; };
  const Z = (rows, cols) => P(rows, cols, 0);
  const w = {
    E: P(V, d, 0.3), Pos: P(T, d, 0.3),
    heads: Array.from({ length: H }, () => ({ Wq: P(d, dh, 1 / Math.sqrt(d)), Wk: P(d, dh, 1 / Math.sqrt(d)), Wv: P(d, dh, 1 / Math.sqrt(d)) })),
    Wo: P(d, d, 0.5 / Math.sqrt(d)), W1: P(d, dff, 1 / Math.sqrt(d)), b1: Z(1, dff), W2: P(dff, d, 0.5 / Math.sqrt(dff)), b2: Z(1, d),
    Wout: P(d, V, 1 / Math.sqrt(d)), bout: Z(1, V),
  };
  const nParams = params.reduce((s, p) => s + p.d.length, 0);
  function forward(ids) {
    const n = ids.length;
    const x0 = add(gather(w.E, ids), gather(w.Pos, Array.from({ length: n }, (_, i) => i)));
    const h = layerNorm(x0), attn = [], outs = [];
    for (const hd of w.heads) {
      const q = matmul(h, hd.Wq), k = matmul(h, hd.Wk), v = matmul(h, hd.Wv);
      const a = softmaxRows(scale(matmul(q, transpose(k)), 1 / Math.sqrt(dh)), true);
      attn.push(a); outs.push(matmul(a, v));
    }
    const x1 = add(x0, matmul(hcat(outs), w.Wo));
    const h2 = layerNorm(x1);
    const x2 = add(x1, addRow(matmul(relu(addRow(matmul(h2, w.W1), w.b1)), w.W2), w.b2));
    const logits = addRow(matmul(layerNorm(x2), w.Wout), w.bout);
    return { logits, attn };
  }
  return { w, params, forward, nParams, V, T, d, H, dff, step: 0 };
}

function adamStep(model, lr, batchSize) {
  model.step++;
  const t = model.step, b1 = 0.9, b2 = 0.98, eps = 1e-8;
  let norm = 0;
  for (const p of model.params) for (let i = 0; i < p.g.length; i++) norm += p.g[i] * p.g[i];
  norm = Math.sqrt(norm);
  const clip = norm > 1 ? 1 / norm : 1;                       // gradient clipping keeps early steps tame
  for (const p of model.params) {
    for (let i = 0; i < p.d.length; i++) {
      const g = p.g[i] * clip;
      p.m[i] = b1 * p.m[i] + (1 - b1) * g;
      p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
      p.d[i] -= lr * (p.m[i] / (1 - b1 ** t)) / (Math.sqrt(p.v[i] / (1 - b2 ** t)) + eps);
      p.g[i] = 0;
    }
  }
}

function trainBatch(model, batch, lr) {
  let total = 0;
  for (const s of batch) {
    const { logits } = model.forward(s.x);
    const loss = crossEntropy(logits, s.y);
    backward(loss, 1 / batch.length);
    total += loss.d[0];
  }
  adamStep(model, lr, batch.length);
  return total / batch.length;
}

// =====================================================================================
// Tasks
// =====================================================================================
function makeTask(kind, seed) {
  if (kind === "repeat") {
    const chars = "abcdefgh".split(""), V = chars.length, T = 12;
    return {
      kind, chars, V, T, d: 16, H: 2, dff: 32, lr: 0.002, genLen: 6, prompt: "bgdafc",
      floor: (5 / 12) * Math.log(V),
      sample(r) { const p = Array.from({ length: 6 }, () => Math.floor(r() * V)); const s = [...p, ...p, p[0]]; return { x: s.slice(0, T), y: s.slice(1, T + 1) }; },
      desc: "Each training example is 6 random letters followed by the <b>same 6 letters again</b>. The first half is pure chance, but once the pattern repeats the model can get it right <i>if it learns to look back 6 positions</i>. Watch the attention maps: a bright stripe appears 6 steps back.",
    };
  }
  const r = rng(seed + 99);
  const subj = ["the cat", "the dog", "a bird", "the fox", "a girl"], verb = ["sat on", "ran to", "jumped over", "looked at", "slept near"], obj = ["the mat", "the park", "the log", "a tree", "the sun"];
  let corpus = "";
  for (let i = 0; i < 400; i++) corpus += `${subj[Math.floor(r() * subj.length)]} ${verb[Math.floor(r() * verb.length)]} ${obj[Math.floor(r() * obj.length)]}. `;
  const chars = [...new Set(corpus)].sort(), V = chars.length, T = 16, ids = [...corpus].map((c) => chars.indexOf(c));
  return {
    kind, chars, V, T, d: 32, H: 2, dff: 64, lr: 0.003, genLen: 70, prompt: "the ", floor: null,
    sample(r) { const s = Math.floor(r() * (ids.length - T - 1)); return { x: ids.slice(s, s + T), y: ids.slice(s + 1, s + T + 1) }; },
    desc: "The model reads random 16-character windows of a tiny made-up text (sentences like “the cat sat on the mat.”) and learns to predict each next <b>character</b>. At first it outputs noise; then spaces and letters; then word-like chunks, then real words and sentence shapes.",
  };
}

// =====================================================================================
// UI
// =====================================================================================
const S = { task: null, model: null, r: null, training: false, losses: [], ema: null, raf: 0, lastUI: 0, temp: 0.8, lr: 0.01, budget: 5 };
const show = (ch) => (ch === " " ? "␣" : ch);
const f3 = (v) => v.toFixed(3);

function build(kind) {
  S.task = makeTask(kind, 1);
  S.r = rng((Math.random() * 1e9) | 0);
  S.model = makeModel({ V: S.task.V, T: S.task.T, d: S.task.d, H: S.task.H, dff: S.task.dff, seed: (Math.random() * 1e6) | 0 });
  S.losses = []; S.ema = null; S.lr = S.task.lr;
  $("#lm-lr").value = S.lr; $("#lm-lr-v").textContent = S.lr;
  $("#lm-prompt").value = S.task.prompt;
  $("#lm-desc").innerHTML = S.task.desc;
  refreshUI(true);
}

function frame() {
  if (!S.training) return;
  const t0 = performance.now();
  do {
    const batch = Array.from({ length: 8 }, () => S.task.sample(S.r));
    const loss = trainBatch(S.model, batch, S.lr);
    S.ema = S.ema == null ? loss : 0.97 * S.ema + 0.03 * loss;
    if (S.model.step % 5 === 0) S.losses.push(S.ema);
  } while (performance.now() - t0 < S.budget);
  const now = performance.now();
  refreshUI(now - S.lastUI > 300);
  if (now - S.lastUI > 300) S.lastUI = now;
  S.raf = requestAnimationFrame(frame);
}

function parsePrompt() {
  const ids = [...$("#lm-prompt").value.toLowerCase()].map((c) => S.task.chars.indexOf(c)).filter((i) => i >= 0);
  return ids.length ? ids : [0];
}
function softmax(v, temp) { const m = Math.max(...v), e = v.map((x) => Math.exp((x - m) / temp)), s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); }
function sampleFrom(p, r) { let u = r(), i = 0; for (; i < p.length - 1; i++) { u -= p[i]; if (u <= 0) break; } return i; }

function generate() {
  const { T, chars, genLen } = S.task, ids = parsePrompt();
  const out = ids.slice();
  for (let k = 0; k < genLen; k++) {
    const { logits } = S.model.forward(out.slice(-T));
    const row = Array.from(logits.d.slice((logits.r - 1) * logits.c));
    out.push(sampleFrom(softmax(row, S.temp), Math.random));
  }
  return { prompt: ids.map((i) => chars[i]).join(""), cont: out.slice(ids.length).map((i) => chars[i]).join("") };
}

function attnSVG(A, labels, cell) {
  const n = A.r, lw = 22, th = 20, W = lw + n * cell, H = th + n * cell;
  let s = `<svg class="heat" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="min-width:${W}px">`;
  for (let j = 0; j < n; j++) s += `<text x="${lw + j * cell + cell / 2}" y="14" class="hl" text-anchor="middle">${show(labels[j])}</text>`;
  for (let i = 0; i < n; i++) {
    s += `<text x="${lw - 6}" y="${th + i * cell + cell / 2 + 4}" class="hl" text-anchor="end">${show(labels[i])}</text>`;
    for (let j = 0; j < n; j++) {
      const v = A.d[i * n + j];
      if (j > i) { s += `<rect x="${lw + j * cell}" y="${th + i * cell}" width="${cell}" height="${cell}" fill="#161d36" stroke="#0b1020"/>`; continue; }
      s += `<rect x="${lw + j * cell}" y="${th + i * cell}" width="${cell}" height="${cell}" fill="rgba(167,139,250,${Math.min(1, v).toFixed(3)})" stroke="#0b1020"><title>${show(labels[i])} → ${show(labels[j])}: ${v.toFixed(3)}</title></rect>`;
      if (cell >= 24 && v >= 0.05) s += `<text x="${lw + j * cell + cell / 2}" y="${th + i * cell + cell / 2 + 3.5}" class="cv" text-anchor="middle">${v.toFixed(2).replace(/^0/, "")}</text>`;
    }
  }
  return s + "</svg>";
}

function drawLoss() {
  const c = $("#lm-loss"), g = c.getContext("2d"), W = c.width, H = c.height, V = S.task.V;
  g.clearRect(0, 0, W, H);
  const top = Math.log(V) * 1.15, Y = (v) => H - 24 - (Math.min(top, Math.max(0, v)) / top) * (H - 36);
  g.font = "13px system-ui"; g.lineWidth = 1;
  const line = (v, col, label) => { g.strokeStyle = col; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(40, Y(v)); g.lineTo(W - 6, Y(v)); g.stroke(); g.setLineDash([]); g.fillStyle = col; g.fillText(label, 44, Y(v) - 4); };
  line(Math.log(V), "#8b97b5", `random guessing = ln ${V} = ${Math.log(V).toFixed(2)}`);
  if (S.task.floor != null) line(S.task.floor, "#34d399", `best possible ≈ ${S.task.floor.toFixed(2)} (first half is pure chance)`);
  g.strokeStyle = "#3a4872"; g.setLineDash([]); g.strokeRect(40.5, 6.5, W - 46, H - 30);
  g.fillStyle = "#8b97b5"; g.fillText("loss", 4, 16); g.fillText("training steps →", W - 120, H - 6);
  const d = S.losses;
  if (d.length > 1) {
    g.beginPath(); g.strokeStyle = "#a78bfa"; g.lineWidth = 2.5;
    d.forEach((v, i) => { const x = 40 + (i / (d.length - 1)) * (W - 46), y = Y(v); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  } else { g.fillStyle = "#8b97b5"; g.fillText("press Train", W / 2 - 30, H / 2); }
}

function refreshUI(heavy) {
  drawLoss();
  $("#lm-stats").innerHTML = `step <b>${S.model.step}</b> · loss <b>${S.ema == null ? "–" : f3(S.ema)}</b> · ${S.model.nParams.toLocaleString()} parameters`;
  $("#lm-train").textContent = S.training ? "⏸ Pause" : "▶ Train";
  if (!heavy) return;
  const { chars, T } = S.task, prompt = parsePrompt().slice(-T);
  const { logits: pl } = S.model.forward(prompt);
  const row = Array.from(pl.d.slice((pl.r - 1) * pl.c)), p = softmax(row, S.temp);
  // attention is shown over the prompt extended with the model's own most likely characters (deterministic, no flicker)
  const ids = prompt.slice(), want = Math.min(T, Math.max(prompt.length, S.task.kind === "repeat" ? 12 : T));
  while (ids.length < want) { const { logits: l } = S.model.forward(ids); const r = Array.from(l.d.slice((l.r - 1) * l.c)); ids.push(r.indexOf(Math.max(...r))); }
  const labels = ids.map((i) => chars[i]), { attn } = S.model.forward(ids);
  const top = p.map((v, i) => ({ v, c: chars[i] })).sort((a, b) => b.v - a.v).slice(0, 6);
  $("#lm-bars").innerHTML = top.map((t) => `<div class="brow"><span>${show(t.c)}</span><div class="bar big"><i style="width:${(t.v * 100).toFixed(1)}%"></i></div><b>${(t.v * 100).toFixed(1)}%</b></div>`).join("");
  const cell = ids.length > 10 ? 26 : 32;
  $("#lm-attn").innerHTML = attn.map((a, h) => `<figure><div class="scroll">${attnSVG(a, labels, cell)}</div><figcaption>head ${h + 1}</figcaption></figure>`).join("");
  const g = generate();
  $("#lm-gen").innerHTML = `<span class="muted">${g.prompt.replace(/ /g, "␣")}</span><b>${g.cont.replace(/ /g, "␣")}</b>`;
}

function initLM() {
  $("#lm-root").innerHTML = `
  <div class="panel">
    <div class="ctl2">
      <label class="sl"><span>task</span><select id="lm-kind"><option value="repeat">Repeat a pattern</option><option value="text">Tiny sentences</option></select></label>
      <label class="sl"><span>learning rate</span><input type="range" id="lm-lr" min="0.0005" max="0.02" step="0.0005" value="0.002"><b id="lm-lr-v">0.002</b></label>
      <label class="sl"><span>speed</span><select id="lm-speed"><option value="5" selected>slow (watch it)</option><option value="14">normal</option><option value="40">fast</option></select></label>
      <button id="lm-train" class="primary">▶ Train</button><button id="lm-reset">Reset model</button>
    </div>
    <p class="note" id="lm-desc"></p>
    <div class="outB">
      <div style="flex:1 1 440px"><canvas id="lm-loss" width="640" height="230"></canvas><div id="lm-stats" class="muted"></div></div>
      <div style="flex:1 1 300px">
        <h4>Ask the model (it updates while it trains)</h4>
        <div class="ctl2"><label class="inl">prompt <input id="lm-prompt" size="18" spellcheck="false"></label>
        <label class="inl">temperature <input type="range" id="lm-temp" min="0.2" max="2" step="0.05" value="0.8"> <b id="lm-temp-v">0.80</b></label>
        <button id="lm-gen-btn">Generate again</button></div>
        <p>Continuation: <span id="lm-gen" class="mono"></span></p>
        <div class="muted small">Probabilities for the very next character:</div><div id="lm-bars" class="bars"></div>
      </div>
    </div>
  </div>
  <div class="panel"><h4 style="margin-top:0">What attention is doing right now</h4><p class="note" style="margin-top:0">Shown for your prompt followed by the model\'s own most likely next characters. Row = a character, bright cells = the earlier characters it looks at to decide what comes next.</p><div class="row top" id="lm-attn"></div></div>
  <div class="panel lm-how">
    <h3>What happens in each training step</h3>
    <ol>
      <li><b>Forward pass:</b> a batch of 8 text windows goes through the transformer from tab 3 (embeddings + position → attention → feed-forward → logits).</li>
      <li><b>Loss:</b> for every position, <b>cross-entropy</b> measures how little probability the model gave to the true next character (−log p). See card F in Basics.</li>
      <li><b>Backward pass:</b> an <b>autograd</b> engine runs backpropagation through every operation (matrix multiplies, softmax, LayerNorm, ReLU, the causal mask…) to get a gradient for every one of the parameters. Same chain rule as tab 2, just on matrices.</li>
      <li><b>Update:</b> <b>Adam</b> nudges each parameter against its gradient, with per-parameter step sizes, then the next batch.</li>
    </ol>
    <p class="note">Differences from real LLMs: a few thousand parameters instead of billions, one layer instead of dozens, characters instead of sub-word tokens, a toy text instead of the internet, and a CPU instead of a GPU cluster. The mechanism is the same.</p>
  </div>`;
  $("#lm-kind").onchange = (e) => { S.training = false; cancelAnimationFrame(S.raf); build(e.target.value); };
  $("#lm-reset").onclick = () => { S.training = false; cancelAnimationFrame(S.raf); build(S.task.kind); };
  $("#lm-train").onclick = () => { S.training = !S.training; if (S.training) { S.raf = requestAnimationFrame(frame); } else { cancelAnimationFrame(S.raf); refreshUI(true); } refreshUI(false); };
  $("#lm-lr").oninput = (e) => { S.lr = +e.target.value; $("#lm-lr-v").textContent = S.lr; };
  $("#lm-speed").onchange = (e) => { S.budget = +e.target.value; };
  $("#lm-temp").oninput = (e) => { S.temp = +e.target.value; $("#lm-temp-v").textContent = S.temp.toFixed(2); refreshUI(true); };
  $("#lm-prompt").oninput = () => refreshUI(true);
  $("#lm-gen-btn").onclick = () => refreshUI(true);
  build("repeat");
}

window.LMCORE = { M, matmul, add, addRow, relu, scale, transpose, softmaxRows, gather, layerNorm, hcat, crossEntropy, backward, makeModel, trainBatch, makeTask };
(window.VNN = window.VNN || {}).initLM = initLM;
})();
