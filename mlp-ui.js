(function () {
"use strict";
const { MLP, DATASETS, rng } = window.NN;
// Backprop playground: step through forward pass, loss, backward pass, weight update.

const $ = (s) => document.querySelector(s);
const POS = "251,146,60", NEG = "56,189,248", GPOS = "244,63,94", GNEG = "52,211,153";
const fmt = (v) => String(+v.toPrecision(2));
const nf = (v) => (v !== 0 && Math.abs(v) < 0.001 ? "≈0" : fmt(v));
const f2 = (v) => v.toFixed(2);
const par = (v) => (v < 0 ? `(${f2(v)})` : f2(v));
const sub = (n) => String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[d]);

const S = {
  net: null, data: [], sample: 0, trace: null, stage: 0, view: "fwd", selI: 0,
  training: false, epoch: 0, losses: [], seed: 1, after: null,
};

function initMLP() {
  $("#btn-build").onclick = () => { S.seed = (Math.random() * 1e6) | 0; build(); };
  for (const id of ["#ds", "#hidden", "#act"]) $(id).onchange = build;
  $("#lr").oninput = () => ($("#lr-val").textContent = (+$("#lr").value).toFixed(2));
  $("#btn-sample").onclick = () => { if (!S.training) { pickSample((Math.random() * S.data.length) | 0); render(); } };
  $("#btn-next").onclick = next;
  $("#btn-train").onclick = toggleTrain;
  for (const r of document.querySelectorAll("input[name=view]"))
    r.onchange = () => { S.view = r.value; render(); };
  $("#net").addEventListener("click", (e) => {
    const g = e.target.closest("[data-i]");
    if (g) { S.selI = +g.dataset.i; render(); }
  });
  $("#plot").addEventListener("click", (e) => {
    if (S.training) return;
    const rc = e.target.getBoundingClientRect();
    const x = ((e.clientX - rc.left) / rc.width) * 2 - 1, y = -(((e.clientY - rc.top) / rc.height) * 2 - 1);
    let best = -1, bd = 0.2;
    S.data.forEach((p, i) => { const d = Math.hypot(p.x[0] - x, p.x[1] - y); if (d < bd) { bd = d; best = i; } });
    if (best >= 0) { pickSample(best); render(); }
  });
  build();
}

function build() {
  S.training = false;
  $("#btn-train").textContent = "▶ Train";
  const hidden = $("#hidden").value.split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => n >= 1 && n <= 8).slice(0, 4);
  if (!hidden.length) hidden.push(3);
  $("#hidden").value = hidden.join(",");
  S.net = new MLP([2, ...hidden, 1], $("#act").value, S.seed);
  S.data = DATASETS[$("#ds").value](150, S.seed);
  S.epoch = 0; S.losses = []; S.after = null;
  pickSample((Math.random() * S.data.length) | 0);
  render();
}

function pickSample(i) {
  S.sample = i; S.stage = 0; S.view = "fwd"; S.after = null;
  retrace();
}
function retrace() {
  const p = S.data[S.sample];
  S.trace = S.net.trace(p.x, [p.y]);
}
const total = () => 2 * S.net.L + 2;

// Which layer the current stage is "about".
function stageLayer(st) {
  const L = S.net.L;
  if (st === 0) return 0;
  if (st <= L) return st;
  if (st === L + 1) return L;
  if (st <= 2 * L + 1) return 2 * L + 2 - st;
  return 1;
}

function next() {
  if (S.training) return;
  const t = total();
  if (S.stage >= t) { pickSample((Math.random() * S.data.length) | 0); render(); return; }
  S.stage++;
  if (S.stage === t) {
    S.net.apply(S.trace.gW, S.trace.gb, +$("#lr").value);
    S.after = S.net.predict(S.data[S.sample].x);
  }
  S.view = S.stage > S.net.L ? "grad" : "fwd";
  S.selI = Math.min(S.selI, S.net.sizes[Math.max(1, stageLayer(S.stage))] - 1);
  render();
}

function toggleTrain() {
  S.training = !S.training;
  $("#btn-train").textContent = S.training ? "⏸ Pause" : "▶ Train";
  if (S.training) { S.stage = 2 * S.net.L + 1; S.view = "grad"; S.after = null; requestAnimationFrame(frame); }
  render();
}

function frame() {
  if (!S.training) return;
  const n = +$("#speed").value, lr = +$("#lr").value, r = rng(S.epoch + S.seed);
  for (let e = 0; e < n; e++) {
    const idx = S.data.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    let sum = 0, cnt = 0;
    for (let k = 0; k < idx.length; k += 10) {
      const g = S.net.batchGrad(idx.slice(k, k + 10).map((i) => S.data[i]));
      S.net.apply(g.gW, g.gb, lr);
      sum += g.loss * Math.min(10, idx.length - k); cnt += Math.min(10, idx.length - k);
    }
    S.losses.push(sum / cnt); S.epoch++;
  }
  retrace();
  render();
  requestAnimationFrame(frame);
}

// ---------- rendering ----------
function render() {
  drawNet(); drawStages(); drawExplain(); drawPlot(); drawLoss();
  $("#btn-next").disabled = S.training;
  $("#btn-sample").disabled = S.training;
  $("#btn-next").textContent = S.stage >= total() ? "New sample ⟳" : "Next step ▶";
  const acc = S.data.filter((p) => (S.net.predict(p.x) > 0.5) === (p.y === 1)).length / S.data.length;
  $("#stats").textContent = `epoch ${S.epoch} · loss ${S.losses.length ? S.losses.at(-1).toFixed(4) : "–"} · accuracy ${(acc * 100).toFixed(0)}%`;
  for (const r of document.querySelectorAll("input[name=view]")) r.checked = r.value === S.view;
}

function color(v, scale, pos, neg) {
  const t = Math.min(1, Math.abs(v) / (scale || 1));
  return `rgba(${v >= 0 ? pos : neg},${(0.12 + 0.88 * t).toFixed(3)})`;
}

function drawNet() {
  const { net, trace: t, stage: st, view } = S, L = net.L, sizes = net.sizes;
  const W = 760, H = 400, padX = 70;
  const px = (l) => padX + (l * (W - 2 * padX)) / L;
  const py = (l, i) => H / 2 + 8 + (i - (sizes[l] - 1) / 2) * Math.min(58, (H - 80) / sizes[l]);
  const fwdTo = Math.min(st, L), bk = Math.max(0, st - (L + 1)), dFrom = L - bk + 1;
  const showFwd = view === "fwd";
  let maxG = 1e-9, maxD = 1e-9;
  for (let l = 1; l <= L; l++) {
    t.gW[l].forEach((r) => r.forEach((g) => (maxG = Math.max(maxG, Math.abs(g)))));
    t.delta[l].forEach((d) => (maxD = Math.max(maxD, Math.abs(d))));
  }
  const hl = stageLayer(st);
  let out = "";
  for (let l = 1; l <= L; l++) {
    for (let j = 0; j < sizes[l]; j++) for (let i = 0; i < sizes[l - 1]; i++) {
      let c, w, op;
      if (showFwd) {
        const v = net.W[l][j][i];
        c = v > 0 ? POS : NEG; w = 0.6 + 3.4 * Math.min(1, Math.abs(v) / 2); op = l <= fwdTo ? 0.85 : 0.18;
      } else {
        const g = t.gW[l][j][i];
        c = g > 0 ? GPOS : GNEG; w = 0.6 + 4 * Math.abs(g) / maxG; op = bk > 0 && l >= dFrom ? 0.9 : 0.12;
      }
      const hot = l === hl && j === S.selI && st > 0;
      out += `<line x1="${px(l - 1)}" y1="${py(l - 1, i)}" x2="${px(l)}" y2="${py(l, j)}" stroke="rgb(${c})" stroke-width="${w}" opacity="${hot ? 1 : op}" ${hot ? 'stroke-dasharray="0"' : ""}/>`;
    }
  }
  const heads = ["Input", ...sizes.slice(1, -1).map((_, i) => `Hidden ${i + 1}`), "Output"];
  for (let l = 0; l <= L; l++) {
    out += `<text x="${px(l)}" y="26" class="lbl" text-anchor="middle">${heads[l]}${l ? ` · ${(l === L ? "σ" : net.act.name)}` : ""}</text>`;
    for (let i = 0; i < sizes[l]; i++) {
      let fill = "#1a2340", txt = "";
      if (showFwd) {
        if (l <= fwdTo) { const v = t.a[l][i]; fill = color(v, 1, POS, NEG); txt = fmt(v); }
      } else if (l >= 1 && bk > 0 && l >= dFrom) {
        const d = t.delta[l][i]; fill = color(d, maxD, GPOS, GNEG); txt = nf(d);
      } else if (l === 0) txt = "";
      const sel = l === hl && i === S.selI && st > 0;
      out += `<g data-i="${i}" class="node"><circle cx="${px(l)}" cy="${py(l, i)}" r="21" fill="${fill}" stroke="${sel ? "#a78bfa" : "#3a4872"}" stroke-width="${sel ? 3 : 1.5}"/>` +
        `<text x="${px(l)}" y="${py(l, i) + 3.5}" text-anchor="middle" class="val">${txt}</text></g>`;
      if (l === 0) out += `<text x="${px(0) - 30}" y="${py(0, i) + 4}" text-anchor="end" class="lbl">x${sub(i + 1)}</text>`;
    }
  }
  const y = S.data[S.sample].y;
  out += `<text x="${px(L) + 34}" y="${py(L, 0) + 4}" class="lbl">${st >= L + 1 ? `y = ${y}` : "ŷ"}</text>`;
  $("#net").innerHTML = out;
  $("#net").setAttribute("viewBox", `0 0 ${W} ${H}`);
}

function drawStages() {
  const L = S.net.L;
  const names = ["Sample", ...Array.from({ length: L }, (_, i) => `Forward ${i + 1}`), "Loss",
    ...Array.from({ length: L }, (_, i) => `Backward ${L - i}`), "Update"];
  $("#stages").innerHTML = names.map((n, i) => `<span class="chip ${i < S.stage ? "done" : ""} ${i === S.stage ? "cur" : ""}">${n}</span>`).join("");
}

function drawExplain() {
  const { net, trace: t, stage: st } = S, L = net.L, p = S.data[S.sample];
  const l = stageLayer(st), j = Math.min(S.selI, net.sizes[Math.max(l, 1)] - 1);
  const lr = +$("#lr").value;
  const fn = (ll) => net.actFor(ll).name;
  const M = (s) => `<div class="math">${s}</div>`;
  let h = "";
  if (S.training) {
    h = `<h3>Training…</h3><p>Each step: forward → loss → backward → update, over mini-batches of 10 samples, repeated for every epoch.
      The diagram shows the gradients for the selected sample <b>(x = ${p.x.map(f2).join(", ")}, y = ${p.y})</b> with the current weights.
      Watch the decision boundary (right) bend to fit the data.</p>`;
  } else if (st === 0) {
    h = `<h3>1 · Pick a sample</h3><p>The network sees one data point: <b>x = (${p.x.map(f2).join(", ")})</b>, true label <b>y = ${p.y}</b>.
      Press <b>Next step</b> to push it through the network. You can also click any dot in the plot to choose a sample.</p>
      <p class="muted">Edge colour/width = weight (orange +, blue −). Node colour = activation.</p>`;
  } else if (st <= L) {
    const a = t.a[l - 1], w = net.W[l][j], terms = w.map((wi, i) => `${par(wi)}·${par(a[i])}`).join(" + ");
    h = `<h3>2 · Forward, layer ${l}</h3><p>Each neuron takes a weighted sum of the previous layer, adds a bias, and squashes it with the activation function.</p>
      ${M(`a<sup>(${l})</sup> = ${fn(l)}( W<sup>(${l})</sup> · a<sup>(${l - 1})</sup> + b<sup>(${l})</sup> )`)}
      <p>Neuron ${j + 1} of this layer <span class="muted">(click a node to change)</span>:</p>
      ${M(`z = ${terms} + ${par(net.b[l][j])} = <b>${f2(t.z[l][j])}</b><br>a = ${fn(l)}(${f2(t.z[l][j])}) = <b>${f2(t.a[l][j])}</b>`)}`;
  } else if (st === L + 1) {
    const yh = t.a[L][0];
    h = `<h3>3 · Loss</h3><p>Compare the prediction ŷ with the truth y. Squared error measures how wrong we are; backprop will compute how to make it smaller.</p>
      ${M(`L = ½ (ŷ − y)² = ½ (${f2(yh)} − ${p.y})² = <b>${t.loss.toFixed(4)}</b>`)}`;
  } else if (st < total()) {
    const dl = t.delta[l][j];
    if (l === L) {
      const yh = t.a[L][0];
      h = `<h3>4 · Backward, output layer</h3><p>Start at the end. δ is the gradient of the loss with respect to a neuron's pre-activation z: <i>how much does the loss change if z nudges up?</i></p>
        ${M(`δ = ∂L/∂ŷ · σ′(z) = (ŷ − y) · ŷ(1 − ŷ)<br>δ = (${f2(yh)} − ${p.y}) · ${f2(yh)}·${f2(1 - yh)} = <b>${fmt(dl)}</b>`)}`;
    } else {
      const terms = t.delta[l + 1].map((d, k) => `${par(net.W[l + 1][k][j])}·${par(+d.toPrecision(2))}`).join(" + ");
      h = `<h3>4 · Backward, layer ${l}</h3><p>Chain rule: the error at this neuron is the next layer's δ sent back along the same weights (transposed), then scaled by the local slope f′(z).</p>
        ${M(`δ<sup>(${l})</sup> = ( W<sup>(${l + 1})ᵀ</sup> · δ<sup>(${l + 1})</sup> ) ⊙ f′(z<sup>(${l})</sup>)`)}
        ${M(`δ = (${terms}) · f′(${f2(t.z[l][j])}) = <b>${fmt(dl)}</b>`)}`;
    }
    const gs = t.gW[l][j].map((g, i) => `∂L/∂w${sub(i + 1)} = δ · a${sub(i + 1)} = ${fmt(dl)} · ${par(t.a[l - 1][i])} = <b>${fmt(g)}</b>`).join("<br>");
    h += `<p>Weight gradient = δ × the input that flowed through that weight (edges show it in the gradient view):</p>${M(gs + `<br>∂L/∂b = δ = <b>${fmt(dl)}</b>`)}`;
  } else {
    const lines = [];
    const jj = Math.min(S.selI, net.sizes[1] - 1);
    for (let i = 0; i < net.sizes[0]; i++) {
      const nw = net.W[1][jj][i], g = t.gW[1][jj][i];
      lines.push(`w${sub(i + 1)}: ${f2(nw + lr * g)} − ${lr.toFixed(2)}·${fmt(g)} = <b>${f2(nw)}</b>`);
    }
    h = `<h3>5 · Update</h3><p>Gradient descent: step every weight and bias a little against its gradient. Learning rate η = ${lr.toFixed(2)}.</p>
      ${M(`w ← w − η · ∂L/∂w`)}<p>Hidden layer 1, neuron ${jj + 1}:</p>${M(lines.join("<br>"))}
      <p>Prediction for this sample: <b>${f2(t.a[L][0])}</b> → <b>${f2(S.after)}</b> (target ${p.y}). Repeat over many samples and the loss falls.</p>`;
  }
  if (h !== S.lastExplain) { S.lastExplain = h; $("#explain").innerHTML = h; }
}

function drawPlot() {
  const c = $("#plot"), g = c.getContext("2d"), N = 44, cs = c.width / N;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const p = S.net.predict([((i + 0.5) / N) * 2 - 1, -(((j + 0.5) / N) * 2 - 1)]);
    g.fillStyle = `rgb(${Math.round(30 + p * 221)},${Math.round(60 + p * 86 + (1 - p) * 60)},${Math.round(220 - p * 160)})`;
    g.globalAlpha = 0.55;
    g.fillRect(i * cs, j * cs, cs + 0.5, cs + 0.5);
  }
  g.globalAlpha = 1;
  S.data.forEach((p, k) => {
    const x = ((p.x[0] + 1) / 2) * c.width, y = ((1 - p.x[1]) / 2) * c.height;
    g.beginPath(); g.arc(x, y, k === S.sample ? 7 : 3.5, 0, 7);
    g.fillStyle = p.y ? "#fb923c" : "#38bdf8"; g.fill();
    g.lineWidth = k === S.sample ? 3 : 1; g.strokeStyle = k === S.sample ? "#fff" : "#0b1020"; g.stroke();
  });
}

function drawLoss() {
  const c = $("#loss"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  g.strokeStyle = "#243052"; g.strokeRect(0.5, 0.5, c.width - 1, c.height - 1);
  const d = S.losses; if (d.length < 2) { g.fillStyle = "#8b97b5"; g.font = "12px system-ui"; g.fillText("loss curve (press Train)", 10, 20); return; }
  const mx = Math.max(...d), step = Math.max(1, Math.floor(d.length / c.width));
  g.beginPath(); g.strokeStyle = "#a78bfa"; g.lineWidth = 2;
  d.forEach((v, i) => { if (i % step) return; const x = (i / (d.length - 1)) * (c.width - 8) + 4, y = c.height - 6 - (v / mx) * (c.height - 12); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}

(window.VNN = window.VNN || {}).initMLP = initMLP;
})();
