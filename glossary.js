(function () {
"use strict";
// Glossary tooltips: terms in the page text get a dotted underline and an explanation on hover / focus / tap.
// Rescans automatically when content is re-rendered. Only the first occurrence per text block is marked.

// n: names (first is the title). cs: case-sensitive. bold: only when inside <b> (for common words).
const G = [
  { n: ["weighted sum"], d: "Every input multiplied by its weight, all added together (plus the bias): z = w₁·x₁ + w₂·x₂ + b. This is the first half of what a neuron computes." },
  { n: ["weight"], d: "A number on a connection saying how much one input matters. Large positive: pushes the neuron up. Negative: pushes it down. Near 0: ignored. Weights are what a network learns." },
  { n: ["bias"], d: "A constant added to the weighted sum. It shifts the neuron's default leaning (for a 2-D neuron: it slides the decision line) regardless of the inputs." },
  { n: ["input"], d: "A number fed into a neuron: either a feature of your data (x₁, x₂) or the output of a neuron in the previous layer." },
  { n: ["output"], d: "What a neuron (or network) produces after its activation function. In the classifiers here, near 1 means “class 1” (orange) and near 0 means “class 0” (blue)." },
  { n: ["activation function", "activation"], d: "A fixed function applied to the weighted sum z. It squashes or bends the value. Without it, stacked layers would collapse into one plain straight-line model." },
  { n: ["neuron"], d: "The basic unit: takes inputs, computes a weighted sum plus bias, then applies an activation function and passes the result on." },
  { n: ["sigmoid", "σ"], d: "Squashes any number into 0…1 with a smooth S-curve: σ(z) = 1/(1+e⁻ᶻ). Handy for outputs that mean “probability of class 1”." },
  { n: ["tanh"], d: "Like sigmoid but squashes into −1…1 and is centred on 0. A common choice for hidden layers." },
  { n: ["ReLU"], d: "Rectified Linear Unit: outputs 0 for negative z and z itself for positive z. Simple, fast, and the default in most modern networks." },
  { n: ["loss"], d: "One number measuring how wrong the model is on the data. Training means finding weights that make it small." },
  { n: ["error"], d: "Prediction minus truth for one example (ŷ − y). The loss is built from these, here by squaring and averaging." },
  { n: ["target"], d: "The correct answer (label) we want the output to match." },
  { n: ["guess", "prediction"], d: "What the model currently outputs (ŷ) for an example, before comparing with the truth." },
  { n: ["gradient descent"], d: "Learning by repeatedly stepping every weight a little in the direction that lowers the loss: w ← w − η · slope." },
  { n: ["gradient"], d: "How much the loss changes if you nudge a weight up slightly (its slope). It points uphill, so learning moves the opposite way." },
  { n: ["slope"], d: "How steeply a curve rises at a point. For the loss curve it tells which direction is downhill and how steep. Also: the w in ŷ = w·x + b is the slope of the fitted line." },
  { n: ["intercept"], d: "Where the fitted line crosses the vertical axis (x = 0). For a neuron this is just the bias." },
  { n: ["learning rate", "η"], d: "The step size η in gradient descent. Too small: learning is slow. Too large: each step overshoots the valley and the loss can blow up." },
  { n: ["backpropagation", "backprop"], d: "An efficient way to compute the gradient of the loss for every weight at once by applying the chain rule layer by layer, from the output back to the input." },
  { n: ["forward pass"], d: "Pushing an input through the network layer by layer to get a prediction." },
  { n: ["backward pass"], d: "Sending the error backwards through the network to work out how much each neuron and weight contributed to it." },
  { n: ["chain rule"], d: "Calculus rule for the slope of a function of a function: multiply the slopes of each step. Backpropagation is the chain rule applied through the layers." },
  { n: ["δ", "delta"], d: "Gradient of the loss with respect to a neuron's pre-activation z: “how much does the loss change if z nudges up?” Weight gradient = δ × the input on that connection." },
  { n: ["hidden layer"], d: "A layer between input and output. Its neurons learn intermediate features that make the final problem easier (this is what lets networks solve XOR)." },
  { n: ["decision line", "decision boundary"], d: "The line (or curve) where the output is exactly 0.5: one side is classified as orange, the other as blue." },
  { n: ["epoch"], d: "One full pass over the whole training set." },
  { n: ["accuracy"], d: "Fraction of data points the network classifies correctly (output on the right side of 0.5)." },
  { n: ["mini-batch", "mini-batches"], d: "A small group of samples (here 10) whose gradients are averaged for one weight update. Cheaper and noisier than using all data at once." },
  { n: ["AND"], cs: true, d: "Logic gate: 1 only if both inputs are 1. Linearly separable, so a single neuron can learn it." },
  { n: ["NAND"], cs: true, d: "“Not AND”: 0 only if both inputs are 1. Also linearly separable." },
  { n: ["OR"], cs: true, d: "Logic gate: 1 if at least one input is 1. Linearly separable." },
  { n: ["XOR"], cs: true, d: "“Exclusive or”: 1 when the inputs differ. The classic example that no single straight line can separate, so it needs a hidden layer." },
  // transformer
  { n: ["token"], d: "A chunk of text the model treats as one unit (here: a word or punctuation mark). Real models use sub-word pieces." },
  { n: ["embedding", "embeddings"], d: "A learned vector of numbers representing a token. Tokens with similar meaning end up with similar vectors." },
  { n: ["positional encoding"], d: "Position information added to embeddings (sin/cos waves of different frequencies), because attention by itself doesn't know word order." },
  { n: ["self-attention", "attention"], d: "Each token looks at all (allowed) tokens and takes a weighted mix of their information, with weights based on how relevant they are to it." },
  { n: ["query"], bold: true, d: "Vector a token uses to ask “what am I looking for?”. It is compared against every token's key." },
  { n: ["key"], bold: true, d: "Vector describing what a token contains, matched against queries. A high query·key score means “pay attention to this token”." },
  { n: ["value"], bold: true, d: "The information a token actually hands over when attended to. Outputs are the attention-weighted sum of values." },
  { n: ["multi-head"], d: "Several attention operations in parallel, each on a smaller slice of the vector, so different heads can specialise in different relationships." },
  { n: ["head", "heads"], d: "One independent attention computation with its own Q/K/V matrices. Their outputs are concatenated and mixed." },
  { n: ["softmax"], d: "Turns a list of scores into positive weights that sum to 1 (bigger score → bigger share). Used for attention weights and next-token probabilities." },
  { n: ["causal mask"], d: "Blocks each token from looking at later tokens, so the model can't cheat by peeking at the future. Used in GPT-style models." },
  { n: ["residual connection", "residual"], d: "Adding a layer's input back to its output (x + f(x)). Gives gradients a shortcut and lets layers refine rather than replace." },
  { n: ["LayerNorm", "layer normalisation"], d: "Rescales each token's vector to mean 0 and variance 1, which keeps numbers stable through many layers." },
  { n: ["feed-forward", "FFN"], d: "A small two-layer MLP applied to each token independently: expand, ReLU, project back. It processes what attention gathered." },
  { n: ["cross-entropy"], d: "Loss for classification: −log of the probability the model gave to the correct answer. Near 0 when it was confident and right, huge when it was confident and wrong. Its gradient with respect to the scores is simply p − y." },
  { n: ["Adam"], cs: true, d: "A popular optimizer: like gradient descent, but it keeps a running average of each parameter's gradient (momentum) and its size, so every parameter gets its own sensible step size." },
  { n: ["autograd"], d: "Automatic differentiation: every operation records how to pass gradients backwards, so backpropagation works for any combination of operations without deriving formulas by hand." },
  { n: ["parameter", "parameters"], d: "Any number the model learns: weights, biases, embeddings. Real language models have billions; the one in tab 4 has a few thousand." },
  { n: ["logits"], d: "Raw scores for each vocabulary word before softmax turns them into probabilities." },
  { n: ["temperature"], d: "Divides logits before softmax. Low: sharper, more deterministic. High: flatter, more random." },
  { n: ["vocabulary"], d: "The set of all tokens the model can predict." },
];

const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const map = new Map();
for (const e of G) {
  e.id = e.n[0];
  for (const n of e.n) { map.set(n.toLowerCase(), e); if (!/s$/i.test(n)) map.set((n + "s").toLowerCase(), e); }
}
const RE = new RegExp("(?<![A-Za-z0-9_])(" + [...map.keys()].sort((a, b) => b.length - a.length).map(esc).join("|") + ")(?![A-Za-z0-9_])", "gi");
const SKIP = new Set(["SVG", "SCRIPT", "STYLE", "BUTTON", "SELECT", "OPTION", "TEXTAREA", "CANVAS", "INPUT", "PRE", "TITLE"]);
const BLOCK = "label,p,li,th,td,h3,h4,figcaption,.desc,.note,.intro,.muted,div";

function scan(root) {
  const nodes = [];
  const w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
    acceptNode(n) {
      if (n.nodeType === 1) {
        if (SKIP.has(n.tagName.toUpperCase()) || n.hidden || n.id === "tip" || n.matches(".term,.chip,.math")) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_SKIP;
      }
      return n.nodeValue.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
    },
  });
  while (w.nextNode()) nodes.push(w.currentNode);
  const seenByBlock = new Map();
  for (const tn of nodes) {
    const parent = tn.parentElement, block = parent.closest(BLOCK) || parent;
    let seen = seenByBlock.get(block);
    if (!seen) { seen = new Set([...block.querySelectorAll(".term")].map((x) => x.dataset.id)); seenByBlock.set(block, seen); }
    const text = tn.nodeValue;
    let frag = null, last = 0, m;
    RE.lastIndex = 0;
    while ((m = RE.exec(text))) {
      const e = map.get(m[1].toLowerCase());
      if (!e || (e.cs && !e.n.includes(m[1])) || (e.bold && parent.tagName !== "B") || seen.has(e.id)) continue;
      seen.add(e.id);
      frag ??= document.createDocumentFragment();
      frag.append(text.slice(last, m.index));
      const s = document.createElement("span");
      s.className = "term"; s.tabIndex = 0; s.dataset.id = e.id; s.textContent = m[1];
      frag.append(s);
      last = m.index + m[1].length;
    }
    if (frag) { frag.append(text.slice(last)); tn.replaceWith(frag); }
  }
}

function initGlossary() {
  const tip = document.createElement("div");
  tip.id = "tip"; tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  let anchor = null, pinned = false;
  const byId = new Map(G.map((e) => [e.id, e]));

  const hide = () => { tip.style.display = "none"; anchor = null; pinned = false; };
  const show = (el) => {
    const e = byId.get(el.dataset.id);
    if (!e) return;
    anchor = el;
    tip.innerHTML = `<b></b><span></span>`;
    tip.firstChild.textContent = e.n[0];
    tip.lastChild.textContent = e.d;
    tip.style.display = "block";
    const r = el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    const left = Math.max(8, Math.min(r.left, innerWidth - tw - 8));
    let top = r.bottom + 8;
    if (top + th > innerHeight - 8) top = Math.max(8, r.top - th - 8);
    tip.style.left = left + "px"; tip.style.top = top + "px";
  };
  const termOf = (t) => (t instanceof Element ? t.closest(".term") : null);

  document.addEventListener("mouseover", (ev) => { const el = termOf(ev.target); if (el && !pinned) show(el); });
  document.addEventListener("mouseout", (ev) => { if (termOf(ev.target) && !pinned) hide(); });
  document.addEventListener("focusin", (ev) => { const el = termOf(ev.target); if (el) show(el); });
  document.addEventListener("focusout", (ev) => { if (termOf(ev.target) && !pinned) hide(); });
  document.addEventListener("click", (ev) => {
    const el = termOf(ev.target);
    if (!el) { hide(); return; }
    ev.preventDefault();
    if (anchor === el && pinned) hide();
    else { show(el); pinned = true; }   // tap (touch) or click pins the tip until the next tap elsewhere
  });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") hide(); });
  addEventListener("scroll", () => { if (anchor) hide(); }, { passive: true });

  const main = document.querySelector("main");
  let queued = false;
  const opts = { childList: true, subtree: true, attributes: true, attributeFilter: ["hidden"] };
  const mo = new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      mo.disconnect();
      scan(main);
      mo.observe(main, opts);
      if (anchor && !anchor.isConnected) hide();
    });
  });
  scan(main);
  mo.observe(main, opts);
}

(window.VNN = window.VNN || {}).initGlossary = initGlossary;
})();
