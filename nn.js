(function () {
"use strict";
// Tiny neural-net core: seeded RNG, datasets, and an MLP with explicit backprop.

function rng(seed) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.gauss = () => {
    let u = 0;
    while (!u) u = next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
  };
  return next;
}

const ACT = {
  tanh: { name: "tanh", f: Math.tanh, d: (z, a) => 1 - a * a },
  sigmoid: { name: "σ", f: (z) => 1 / (1 + Math.exp(-z)), d: (z, a) => a * (1 - a) },
  relu: { name: "ReLU", f: (z) => Math.max(0, z), d: (z) => (z > 0 ? 1 : 0) },
};

const DATASETS = {
  xor(n, seed) {
    const r = rng(seed + 11);
    return Array.from({ length: n }, () => {
      const x = [r() * 2 - 1, r() * 2 - 1];
      return { x, y: x[0] * x[1] > 0 ? 1 : 0 };
    });
  },
  circle(n, seed) {
    const r = rng(seed + 12);
    return Array.from({ length: n }, () => {
      const x = [r() * 2 - 1, r() * 2 - 1];
      return { x, y: Math.hypot(x[0], x[1]) < 0.55 ? 1 : 0 };
    });
  },
  blobs(n, seed) {
    const r = rng(seed + 13);
    return Array.from({ length: n }, (_, i) => {
      const y = i % 2;
      const c = y ? 0.5 : -0.5;
      return { x: [c + r.gauss() * 0.22, c + r.gauss() * 0.22], y };
    });
  },
  spiral(n, seed) {
    const r = rng(seed + 14);
    return Array.from({ length: n }, (_, i) => {
      const y = i % 2;
      const t = r() * 0.9 + 0.1;
      const ang = t * 3.2 * Math.PI + y * Math.PI;
      return { x: [t * 0.95 * Math.cos(ang) + r.gauss() * 0.03, t * 0.95 * Math.sin(ang) + r.gauss() * 0.03], y };
    });
  },
};

// Weights W[l] is (out x in) for l = 1..L ; W[0] unused so indices match layers.
class MLP {
  constructor(sizes, hiddenAct, seed) {
    this.sizes = sizes;
    this.act = ACT[hiddenAct];
    this.out = ACT.sigmoid;
    this.L = sizes.length - 1;
    const r = rng(seed);
    this.W = [null];
    this.b = [null];
    for (let l = 1; l <= this.L; l++) {
      const nin = sizes[l - 1], nout = sizes[l];
      const s = Math.sqrt(2 / (nin + nout));
      this.W.push(Array.from({ length: nout }, () => Array.from({ length: nin }, () => r.gauss() * s * 1.6)));
      this.b.push(new Array(nout).fill(0));
    }
  }

  actFor(l) {
    return l === this.L ? this.out : this.act;
  }

  predict(x) {
    let a = x;
    for (let l = 1; l <= this.L; l++) {
      const f = this.actFor(l).f;
      const W = this.W[l], b = this.b[l];
      a = W.map((row, j) => {
        let z = b[j];
        for (let i = 0; i < row.length; i++) z += row[i] * a[i];
        return f(z);
      });
    }
    return a[0];
  }

  // Forward + backward for one sample. Loss = ½ Σ (ŷ - y)².
  trace(x, y) {
    const L = this.L;
    const a = [x], z = [null];
    for (let l = 1; l <= L; l++) {
      const f = this.actFor(l).f;
      const zl = this.W[l].map((row, j) => row.reduce((s, w, i) => s + w * a[l - 1][i], this.b[l][j]));
      z.push(zl);
      a.push(zl.map(f));
    }
    const delta = new Array(L + 1).fill(null);
    delta[L] = a[L].map((ah, j) => (ah - y[j]) * this.out.d(z[L][j], ah));
    for (let l = L - 1; l >= 1; l--) {
      const fd = this.act.d;
      delta[l] = a[l].map((al, i) => {
        let s = 0;
        for (let k = 0; k < this.sizes[l + 1]; k++) s += this.W[l + 1][k][i] * delta[l + 1][k];
        return s * fd(z[l][i], al);
      });
    }
    const gW = [null], gb = [null];
    for (let l = 1; l <= L; l++) {
      gW.push(delta[l].map((d) => a[l - 1].map((ai) => d * ai)));
      gb.push(delta[l].slice());
    }
    const loss = 0.5 * a[L].reduce((s, ah, j) => s + (ah - y[j]) ** 2, 0);
    return { a, z, delta, gW, gb, loss };
  }

  apply(gW, gb, lr) {
    for (let l = 1; l <= this.L; l++) {
      for (let j = 0; j < this.sizes[l]; j++) {
        for (let i = 0; i < this.sizes[l - 1]; i++) this.W[l][j][i] -= lr * gW[l][j][i];
        this.b[l][j] -= lr * gb[l][j];
      }
    }
  }

  // Mean gradient over a batch of {x, y}.
  batchGrad(batch) {
    let acc = null, loss = 0;
    for (const s of batch) {
      const t = this.trace(s.x, [s.y]);
      loss += t.loss;
      if (!acc) acc = { gW: t.gW, gb: t.gb };
      else {
        for (let l = 1; l <= this.L; l++) {
          t.gW[l].forEach((row, j) => row.forEach((v, i) => (acc.gW[l][j][i] += v)));
          t.gb[l].forEach((v, j) => (acc.gb[l][j] += v));
        }
      }
    }
    const n = batch.length;
    for (let l = 1; l <= this.L; l++) {
      acc.gW[l].forEach((row) => row.forEach((_, i) => (row[i] /= n)));
      acc.gb[l].forEach((_, j) => (acc.gb[l][j] /= n));
    }
    return { ...acc, loss: loss / n };
  }
}

window.NN = { rng, ACT, DATASETS, MLP };
})();
