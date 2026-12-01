(function () {
"use strict";
const { rng } = window.NN;
// Transformer walkthrough: one decoder block with seeded random weights, every intermediate shown.

const $ = (s) => document.querySelector(s);
const D = 8, DFF = 16;
const COMMON = ["the", "a", "and", "of", "to", "in", "is", "it", "was", "on", "cat", "dog", "sat", "ran", "mat", "he", "she", "that", "with", ".", ","];
let last = null;
const st = { text: "the cat sat on the mat because it was tired", seed: 3, heads: 2, scale: true, causal: true, q: null, head: 0, temp: 1, merges: null, timer: null };

// ---------- linear algebra on arrays of arrays ----------
const matmul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
const addBias = (A, b) => A.map((r) => r.map((v, j) => v + b[j]));
const softmax = (r) => { const m = Math.max(...r), e = r.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
const layerNorm = (A) => A.map((r) => { const mu = r.reduce((a, b) => a + b, 0) / r.length, va = r.reduce((a, b) => a + (b - mu) ** 2, 0) / r.length; return r.map((v) => (v - mu) / Math.sqrt(va + 1e-5)); });
const hstack = (Ms) => Ms[0].map((_, i) => Ms.flatMap((M) => M[i]));

const hash = (s) => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; };
const embedWord = (w, seed) => { const r = rng(hash(w) + seed * 7919); return Array.from({ length: D }, () => r.gauss()); };
const posEnc = (n) => Array.from({ length: n }, (_, p) => Array.from({ length: D }, (_, k) => {
  const a = p / Math.pow(10000, (2 * Math.floor(k / 2)) / D);
  return k % 2 ? Math.cos(a) : Math.sin(a);
}));

function tokenize(text) { return (text.toLowerCase().match(/[a-z0-9']+|[^\sa-z0-9']/g) || []).slice(0, 12); }

// ---------- toy byte-pair encoding (BPE) ----------
// Trained once, in the browser, on a small built-in text. "▁" marks the start of a word (a space).
const BPE_CORPUS = `the cat sat on the mat. the dog sat on the log. the cat and the dog ran to the park. they were walking and talking and running in the sun.
she believed it was unbelievable that he was tired. he was thinking about learning and teaching. the teacher was teaching the students about tokens and tokenization.
we are learning how a computer is reading and writing text. the rain in spain stays mainly in the plain. unhappy, unlikely, undone: the unknown is not unusual.
the walker walked, the talker talked, the runner ran. looking, cooking, jumping, playing, working, singing. a token is a piece of text, and the model reads tokens, not letters.
nation, station, action, information, translation, generation, creation. it was cold and the wind was blowing, the children were playing in the garden with their friends,
and everyone was happy to be there. the quick brown fox jumps over the lazy dog. another day, another word, another token, another piece of the sentence.
the cat sat on the mat because it was tired. the dog sat on the mat because it was cold. because it was late, the tired cat sat on the mat.`;

const mergePair = (sym, a, b) => { const o = []; for (let i = 0; i < sym.length; i++) { if (sym[i] === a && sym[i + 1] === b) { o.push(a + b); i++; } else o.push(sym[i]); } return o; };
function trainBPE(text, k) {
  const freq = new Map();
  for (const w of text.toLowerCase().match(/[a-z']+/g)) freq.set(w, (freq.get(w) || 0) + 1);
  const words = [...freq].map(([w, c]) => ({ sym: ["▁", ...w], c }));
  const merges = [];
  for (let i = 0; i < k; i++) {
    const pairs = new Map();
    for (const { sym, c } of words) for (let j = 0; j < sym.length - 1; j++) { const key = sym[j] + "\0" + sym[j + 1]; pairs.set(key, (pairs.get(key) || 0) + c); }
    let best = null, bc = 1;
    for (const [key, c] of pairs) if (c > bc) { best = key; bc = c; }
    if (!best) break;
    const [a, b] = best.split("\0");
    merges.push([a, b, bc]);
    for (const w of words) w.sym = mergePair(w.sym, a, b);
  }
  return merges;
}
const BPE = trainBPE(BPE_CORPUS, 120);
const bpeWord = (word, n) => { let sym = ["▁", ...word]; for (let i = 0; i < n && i < BPE.length; i++) sym = mergePair(sym, BPE[i][0], BPE[i][1]); return sym; };

function bpeView(words) {
  const n = st.merges, toks = words.flatMap((w) => bpeWord(w, n));
  const chars = words.reduce((a, w) => a + w.length, 0), pieces = toks.length;
  const chips = toks.map((t) => `<span class="bt">${t.replace(/^▁/, "<i>▁</i>")}</span>`).join("");
  const last = n > 0 ? `last merge #${n}: <code>${BPE[n - 1][0]}</code> + <code>${BPE[n - 1][1]}</code> → <code>${BPE[n - 1][0] + BPE[n - 1][1]}</code> <span class="muted">(seen ${BPE[n - 1][2]}× in the training text)</span>` : "No merges yet: every character is its own token.";
  return `<div class="bpe">${chips}</div>
    <p class="note">${last}</p>
    <p><b>${pieces}</b> sub-word tokens for <b>${words.length}</b> words (${chars} letters). ${n === 0 ? "" : `Whole-word tokenisation would use ${words.length}; characters alone would use ${chars + words.length}.`}</p>`;
}

function run(tokens) {
  const r = rng(st.seed * 101 + st.heads);
  const g = (rows, cols, s) => Array.from({ length: rows }, () => Array.from({ length: cols }, () => r.gauss() * s));
  const H = st.heads, dh = D / H, n = tokens.length;
  const E = tokens.map((w) => embedWord(w, st.seed)), PE = posEnc(n), X = add(E, PE);
  const heads = Array.from({ length: H }, () => {
    const Wq = g(D, dh, 1.2 / Math.sqrt(D)), Wk = g(D, dh, 1.2 / Math.sqrt(D)), Wv = g(D, dh, 1 / Math.sqrt(D));
    const Q = matmul(X, Wq), K = matmul(X, Wk), V = matmul(X, Wv);
    const raw = matmul(Q, T(K));
    const scaled = raw.map((row) => row.map((v) => (st.scale ? v / Math.sqrt(dh) : v)));
    const masked = scaled.map((row, i) => row.map((v, j) => (st.causal && j > i ? -Infinity : v)));
    const A = masked.map(softmax);
    return { Q, K, V, raw, scaled, masked, A, O: matmul(A, V) };
  });
  const Wo = g(D, D, 1 / Math.sqrt(D));
  const concat = hstack(heads.map((h) => h.O)), mha = matmul(concat, Wo);
  const res1 = add(X, mha), X1 = layerNorm(res1);
  const W1 = g(D, DFF, 1 / Math.sqrt(D)), b1 = Array.from({ length: DFF }, () => r.gauss() * 0.1);
  const W2 = g(DFF, D, 1 / Math.sqrt(DFF)), b2 = Array.from({ length: D }, () => r.gauss() * 0.1);
  const ffnH = addBias(matmul(X1, W1), b1).map((row) => row.map((v) => Math.max(0, v)));
  const ffnO = addBias(matmul(ffnH, W2), b2);
  const res2 = add(X1, ffnO), X2 = layerNorm(res2);
  const vocab = [...new Set([...tokens, ...COMMON])];
  const VE = vocab.map((w) => embedWord(w, st.seed));
  return { tokens, n, H, dh, E, PE, X, heads, concat, mha, res1, X1, ffnH, ffnO, res2, X2, vocab, VE };
}

// ---------- heatmap rendering ----------
function heat(M, o = {}) {
  const rows = M.length, cols = M[0].length, cell = o.cell || 34;
  const lw = o.rowLabels ? Math.max(...o.rowLabels.map((s) => s.length)) * 8.5 + 14 : 0, rot = !!o.colLabels && Math.max(...o.colLabels.map((s) => s.length)) * 8 > cell, th = o.colLabels ? (rot ? 62 : 20) : 0;
  const finite = M.flat().filter(Number.isFinite);
  const mx = o.max || Math.max(1e-9, ...finite.map(Math.abs));
  const W = lw + cols * cell + (rot ? 28 : 0), Hh = th + rows * cell;
  let out = `<svg class="heat" viewBox="0 0 ${W} ${Hh}" width="${W}" height="${Hh}" style="min-width:${W}px">`;
  if (o.colLabels) o.colLabels.forEach((c, j) => { const x = lw + j * cell + cell / 2; out += rot ? `<text x="${x}" y="${th - 6}" class="hl" transform="rotate(-40 ${x} ${th - 6})">${c}</text>` : `<text x="${x}" y="14" class="hl" text-anchor="middle">${c}</text>`; });
  for (let i = 0; i < rows; i++) {
    if (o.rowLabels) out += `<text x="${lw - 6}" y="${th + i * cell + cell / 2 + 4}" class="hl ${o.qRows ? "clk" : ""} ${o.qRows && i === st.q ? "selq" : ""}" text-anchor="end" ${o.qRows ? `data-q="${i}"` : ""}>${o.rowLabels[i]}</text>`;
    for (let j = 0; j < cols; j++) {
      const v = M[i][j], x = lw + j * cell, y = th + i * cell;
      if (v === -Infinity) {
        out += `<rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="#161d36" stroke="#0b1020"><title>masked (−∞): cannot attend to the future</title></rect><text x="${x + cell / 2}" y="${y + cell / 2 + 4}" class="cv" fill="#4a5578" text-anchor="middle">×</text>`;
        continue;
      }
      const t = Math.min(1, Math.abs(v) / mx);
      const fill = o.scheme === "seq" ? `rgba(167,139,250,${t.toFixed(3)})` : `rgba(${v >= 0 ? "251,146,60" : "56,189,248"},${(t * 0.9).toFixed(3)})`;
      out += `<rect x="${x}" y="${y}" width="${cell}" height="${cell}" fill="${fill}" stroke="#0b1020"><title>${o.rowLabels ? o.rowLabels[i] + " · " : ""}[${i},${j}] = ${v.toFixed(4)}</title></rect>`;
      if (o.numbers !== false && cell >= 26) out += `<text x="${x + cell / 2}" y="${y + cell / 2 + 3.5}" class="cv" text-anchor="middle">${o.scheme === "seq" ? v.toFixed(2).replace(/^0/, "") : v.toFixed(1)}</text>`;
    }
  }
  if (o.qRows && st.q != null) out += `<rect x="${lw}" y="${th + st.q * cell}" width="${cols * cell}" height="${cell}" fill="none" stroke="#a78bfa" stroke-width="2"/>`;
  return out + "</svg>";
}

const dimLabels = (n) => Array.from({ length: n }, (_, i) => `d${i}`);
const card = (id, num, title, desc, body) => `<article class="card" id="${id}"><h3><span class="num">${num}</span>${title}</h3><div class="desc">${desc}</div>${body}</article>`;
const fig = (cap, svg) => `<figure><div class="scroll">${svg}</div><figcaption>${cap}</figcaption></figure>`;

// ---------- main render ----------
function render() {
  if (st.timer) { clearInterval(st.timer); st.timer = null; }
  const tokens = tokenize(st.text);
  const root = $("#tf-out");
  if (tokens.length < 2) { root.innerHTML = `<p class="muted">Type at least two words.</p>`; return; }
  if (st.q == null || st.q >= tokens.length) st.q = tokens.length - 1;
  if (st.head >= st.heads) st.head = 0;
  const m = run(tokens), rl = tokens, q = st.q, h = m.heads[st.head];
  let html = "";

  html += `<div class="flow">${[["s1", "Tokens"], ["s1b", "Sub-words"], ["s2", "Embed + position"], ["s3", "Self-attention"], ["s4", "Add & Norm"], ["s5", "Feed-forward"], ["s6", "Add & Norm"], ["s7", "Next-token"]]
    .map(([id, n]) => `<a href="#${id}">${n}</a>`).join("<i>→</i>")}</div>`;

  html += card("s1", 1, "Tokens", `Text is cut into tokens (here: words and punctuation). Each gets an id. <b>Click a token</b> to choose the query token studied below.`,
    `<div class="tokens">${tokens.map((t, i) => `<button class="tok ${i === q ? "sel" : ""}" data-q="${i}"><small>${i}</small>${t}</button>`).join("")}</div>`);

  if (st.merges == null || st.merges > BPE.length) st.merges = BPE.length;
  html += card("s1b", "1b", "Sub-word tokens (BPE)",
    `Real models rarely use whole words. <b>Byte-pair encoding</b> starts from single characters and repeatedly merges the most frequent adjacent pair into one new token. Common words end up as one token; rare or new words are split into reusable pieces, so the model never meets an “unknown word”.
     Drag <b>merges applied</b> from 0 (just characters) up to all ${BPE.length}, or press play. “▁” marks the start of a word. This toy was trained on a tiny built-in text; real tokenizers learn tens of thousands of merges from huge corpora. <b>Try typing a long or odd word above</b> (“unbelievable”, “tokenization”, “zzyzx”).
     The rest of this page keeps whole-word tokens so the matrices stay readable.`,
    `<div class="ctl2"><label class="inl">merges applied <input type="range" id="tf-merges" min="0" max="${BPE.length}" value="${st.merges}"> <b id="tf-merges-v">${st.merges}</b></label> <button id="tf-play">▶ Play</button></div>
     <div id="tf-bpe">${bpeView(tokens)}</div>`);

  html += card("s2", 2, "Embedding + positional encoding",
    `Every token id is looked up in an embedding table → a vector of d<sub>model</sub> = ${D} numbers (learned in a real model, random here). Attention has no notion of order, so a <b>position vector</b> (sin/cos waves of different frequencies) is added: <code>X = E + PE</code>.`,
    `<div class="row">${fig("E: token embeddings (n × d)", heat(m.E, { rowLabels: rl, colLabels: dimLabels(D), qRows: true }))}<span class="op">+</span>${fig("PE: positions", heat(m.PE, { rowLabels: rl.map((_, i) => "pos " + i), colLabels: dimLabels(D) }))}<span class="op">=</span>${fig("X: input to the block", heat(m.X, { rowLabels: rl, colLabels: dimLabels(D), qRows: true }))}</div>`);

  const tabs = Array.from({ length: m.H }, (_, i) => `<button class="tab ${i === st.head ? "on" : ""}" data-head="${i}">Head ${i + 1}</button>`).join("");
  const scores = h.masked[q].map((v, j) => ({ j, raw: h.raw[q][j], sc: h.scaled[q][j], ok: Number.isFinite(v), w: h.A[q][j] }));
  const mxS = Math.max(...scores.filter((s) => s.ok).map((s) => s.sc));
  const rows = scores.map((s) => `<tr class="${s.ok ? "" : "off"}"><td>${rl[s.j]}</td><td>${s.raw.toFixed(2)}</td><td>${st.scale ? s.sc.toFixed(2) : "—"}</td><td>${s.ok ? Math.exp(s.sc - mxS).toFixed(3) : "0 (masked)"}</td><td><div class="bar"><i style="width:${(s.w * 100).toFixed(1)}%"></i></div> ${s.w.toFixed(3)}</td></tr>`).join("");
  const arc = arcDiagram(rl, h.A[q], q);
  html += card("s3", 3, "Multi-head self-attention",
    `Each token makes three vectors with learned matrices: a <b>query</b> (what am I looking for?), a <b>key</b> (what do I contain?) and a <b>value</b> (what do I hand over?).
     Scores <code>QKᵀ${st.scale ? "/√d<sub>k</sub>" : ""}</code> compare every query with every key; <b>softmax</b> turns each row into weights summing to 1;
     the output is the weighted mix of values: <code>softmax(QKᵀ/√d<sub>k</sub>)·V</code>. Heads (${m.H}) do this in parallel on ${m.dh}-dim slices so they can specialise.`,
    `<div class="tabs">${tabs}</div>
     <div class="row">${fig("Q (n × d<sub>k</sub>)", heat(h.Q, { rowLabels: rl, colLabels: dimLabels(m.dh), qRows: true }))}${fig("K", heat(h.K, { rowLabels: rl, colLabels: dimLabels(m.dh) }))}${fig("V", heat(h.V, { rowLabels: rl, colLabels: dimLabels(m.dh) }))}</div>
     <div class="row">${fig(`Scores ${st.scale ? "QKᵀ/√d<sub>k</sub>" : "QKᵀ"} (row = query, col = key)${st.causal ? "; × = causal mask" : ""}`, heat(h.masked, { rowLabels: rl, colLabels: rl, qRows: true }))}
       ${fig("Attention weights = softmax of each row", heat(h.A, { rowLabels: rl, colLabels: rl, scheme: "seq", max: 1, qRows: true }))}
       ${fig("Output = weights · V", heat(h.O, { rowLabels: rl, colLabels: dimLabels(m.dh), qRows: true }))}</div>
     <h4>Zoom in: query “${rl[q]}” (position ${q}), head ${st.head + 1}</h4>
     <div class="row top">${arc}<div class="scroll"><table class="tbl"><tr><th>key</th><th>q·k</th><th>÷√d<sub>k</sub></th><th>exp(·−max)</th><th>weight</th></tr>${rows}</table></div></div>
     <p class="note">${st.scale ? "Scaling by √d<sub>k</sub> keeps scores small so softmax stays soft. Untick it above to watch attention get spikier." : "Without √d<sub>k</sub> scaling, scores have larger variance and softmax saturates toward one-hot: gradients vanish in real training."}
     ${st.causal ? "Causal mask: a token may only look at itself and earlier tokens (GPT-style), which is why the upper triangle is empty." : "No mask: every token sees every other token (BERT-style, bidirectional)."}</p>`);

  html += card("s4", 4, "Merge heads, residual + LayerNorm",
    `Head outputs are concatenated and mixed by W<sub>O</sub>. The result is <b>added to the input</b> (residual connection: gives gradients a shortcut and lets layers refine rather than replace) then each row is normalised to mean 0, variance 1 (LayerNorm).`,
    `<div class="row">${fig("concat(heads)", heat(m.concat, { rowLabels: rl, colLabels: dimLabels(D), qRows: true }))}<span class="op">→ W<sub>O</sub> →</span>${fig("attention output", heat(m.mha, { rowLabels: rl, colLabels: dimLabels(D) }))}<span class="op">+ X →</span>${fig("LayerNorm(X + attn)", heat(m.X1, { rowLabels: rl, colLabels: dimLabels(D), qRows: true }))}</div>`);

  html += card("s5", 5, "Feed-forward network",
    `Applied to each token independently: expand to ${DFF} dims, ReLU, project back to ${D}. Attention moves information <i>between</i> tokens; the FFN <i>processes</i> it per token (a lot of a transformer's knowledge is stored here). This is just the MLP from the first tab!`,
    `<div class="row">${fig(`hidden = ReLU(X W₁ + b₁)  (n × ${DFF})`, heat(m.ffnH, { rowLabels: rl, colLabels: dimLabels(DFF), cell: 30, qRows: true }))}<span class="op">→ W₂ →</span>${fig("FFN output", heat(m.ffnO, { rowLabels: rl, colLabels: dimLabels(D) }))}</div>`);

  html += card("s6", 6, "Residual + LayerNorm again",
    `Another residual add and normalisation. Real models stack this whole block dozens of times (12, 96, …); each layer's output is the next layer's input.`,
    `<div class="row">${fig("final hidden states (n × d)", heat(m.X2, { rowLabels: rl, colLabels: dimLabels(D), qRows: true }))}</div>`);

  last = m;
  html += card("s7", 7, `Next-token prediction after “${rl[q]}”`,
    `The hidden state of the chosen position is compared (dot product) with every vocabulary embedding (“weight tying”), giving <b>logits</b>; softmax turns them into probabilities. <b>Temperature</b> flattens (high) or sharpens (low) the distribution; sampling from it generates text one token at a time.
     <br><b class="warn">Weights here are random, not trained</b>, so predictions are meaningless. The point is the mechanics: training (backprop, as in tab 2, through all these matrices) is what turns these shapes into language.`,
    `<label class="inl">temperature <input type="range" id="tf-temp" min="0.1" max="3" step="0.05" value="${st.temp}"> <b id="tf-temp-v">${st.temp.toFixed(2)}</b></label>
     <div class="bars" id="tf-bars">${bars(m, q)}</div>`);

  const keep = window.scrollY;
  root.innerHTML = html;
  window.scrollTo(0, keep);
}

function bars(m, q) {
  const v = m.X2[q], logits = m.VE.map((e) => e.reduce((s, x, k) => s + x * v[k], 0) / Math.sqrt(D));
  const probs = softmax(logits.map((l) => l / st.temp));
  const top = probs.map((p, i) => ({ p, w: m.vocab[i] })).sort((a, b) => b.p - a.p).slice(0, 8);
  return top.map((t) => `<div class="brow"><span>${t.w}</span><div class="bar big"><i style="width:${(t.p * 100).toFixed(1)}%"></i></div><b>${(t.p * 100).toFixed(1)}%</b></div>`).join("");
}

function arcDiagram(labels, w, q) {
  const gap = 72, W = labels.length * gap + 20, H = 160, y0 = 140;
  const x = (i) => 10 + gap / 2 + i * gap;
  let s = `<svg width="${W}" height="${H}">`;
  w.forEach((wt, j) => {
    if (wt < 0.004) return;
    const x1 = x(q), x2 = x(j), mid = (x1 + x2) / 2, lift = j === q ? 40 : Math.min(100, 20 + Math.abs(x2 - x1) * 0.45);
    s += `<path d="M${x1},${y0 - 14} Q${mid},${y0 - 14 - lift * 1.6} ${x2},${y0 - 14}" fill="none" stroke="#a78bfa" stroke-width="${(1 + wt * 10).toFixed(1)}" stroke-linecap="round" opacity="${(0.25 + 0.75 * wt).toFixed(2)}"/>`;
  });
  labels.forEach((l, i) => (s += `<text x="${x(i)}" y="${y0 + 8}" class="hl ${i === q ? "selq" : ""}" text-anchor="middle">${l}</text>`));
  return s + "</svg>";
}

function setMerges(n, moveSlider) {
  st.merges = n;
  $("#tf-merges-v").textContent = n;
  if (moveSlider) $("#tf-merges").value = n;
  $("#tf-bpe").innerHTML = bpeView(tokenize(st.text));
}
function playBPE() {
  if (st.timer) { clearInterval(st.timer); st.timer = null; $("#tf-play").textContent = "▶ Play"; return; }
  if (st.merges >= BPE.length) setMerges(0, true);
  $("#tf-play").textContent = "⏸ Pause";
  st.timer = setInterval(() => {
    if (st.merges >= BPE.length) { clearInterval(st.timer); st.timer = null; $("#tf-play").textContent = "▶ Play"; return; }
    setMerges(st.merges + 1, true);
  }, 140);
}

function initTF() {
  const root = $("#tf-out");
  $("#tf-text").oninput = (e) => { st.text = e.target.value; render(); };
  $("#tf-seed").onclick = () => { st.seed = (Math.random() * 1e5) | 0; render(); };
  $("#tf-heads").onchange = (e) => { st.heads = +e.target.value; render(); };
  $("#tf-scale").onchange = (e) => { st.scale = e.target.checked; render(); };
  $("#tf-mask").onchange = (e) => { st.causal = e.target.checked; render(); };
  root.addEventListener("click", (e) => {
    const q = e.target.closest("[data-q]"), hd = e.target.closest("[data-head]");
    if (e.target.closest("#tf-play")) { playBPE(); return; }
    if (q) { st.q = +q.dataset.q; render(); } else if (hd) { st.head = +hd.dataset.head; render(); }
  });
  root.addEventListener("input", (e) => {
    if (e.target.id === "tf-merges") { if (st.timer) { clearInterval(st.timer); st.timer = null; } setMerges(+e.target.value, false); return; }
    if (e.target.id === "tf-temp") { st.temp = +e.target.value; $("#tf-temp-v").textContent = st.temp.toFixed(2); $("#tf-bars").innerHTML = bars(last, st.q); }
  });
  $("#tf-text").value = st.text;
  render();
}

(window.VNN = window.VNN || {}).initTF = initTF;
})();
