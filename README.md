# VisualNN

Interactive visualizer for learning how neural networks work: neurons, loss, gradient
descent, backpropagation, and a transformer block. Plain HTML/CSS/JavaScript: no build
step, no dependencies.

## Tabs

1. **Basics** – one neuron, a neuron drawing a decision line (AND/OR/XOR), what loss is,
   gradient descent on one weight, and a hidden layer solving XOR. Also softmax + cross-entropy. Hover (or tap) the
   dotted-underlined words for explanations.
2. **Backprop playground** – small MLP on 2-D datasets. Step one sample through forward
   pass → loss → backward pass (δ and gradient per weight, with real numbers) → update,
   or train on the whole dataset and watch the decision boundary.
3. **Transformer walkthrough** – one decoder block with random weights: embeddings +
   positional encoding, Q/K/V per head, scaled scores, causal mask, softmax attention,
   residual + LayerNorm, FFN, next-token probabilities.

4. **Train it** – a tiny GPT-style language model trained live in the browser with a
   hand-written autograd engine and Adam. Watch the loss fall and attention patterns appear.

Works on phones too.

## Run locally

Just open `index.html` in a browser (plain scripts, no server needed). Or serve the folder
with any static server, e.g. `python3 -m http.server` / `npx serve`.

If you update the files and a browser shows stale behaviour, hard-reload, or bump the
`?v=` number on the script/stylesheet tags in `index.html`.

## Files

- `index.html`, `style.css`, `main.js` – page shell, styles, tab wiring
- `basics.js` – Basics tab
- `nn.js` – seeded RNG, datasets, MLP with explicit backprop
- `mlp-ui.js` – Backprop playground
- `tf.js` – Transformer walkthrough (incl. a toy BPE tokenizer)
- `lm.js` – autograd engine, tiny transformer, Adam, and the "Train it" tab
- `glossary.js` – hover/tap term explanations
