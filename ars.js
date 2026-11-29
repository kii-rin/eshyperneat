// ARS (Augmented Random Search, Mania et al. 2018, version V2-t) on a linear brain.
// Each update tries `dirs` random directions, plays the brain nudged forward and backward along each one on the
// same level, and steps along the `top` directions where the two sides differed most. Inputs are normalised with
// running statistics of every state seen. Optional hidden layer (hidden > 0) for harder games.
import { mlpNet, mlpSize } from './eshyperneat.js';

// Settings and their defaults: METHODS.ars in eshyperneat.js.

const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.283185 * Math.random());

export class ARS {
  constructor(P, env) {
    this.P = P; this.env = env; this.nIn = env.inputs.length; this.nOut = env.outputs.length;
    this.sizes = P.hidden > 0 ? [this.nIn, P.hidden, this.nOut] : [this.nIn, this.nOut];
    this.n = mlpSize(this.sizes);
    this.theta = new Float64Array(this.n); // linear: starts at zero, as in the paper
    if (P.hidden > 0) { const s = this.sizes, g = 1 / Math.sqrt(s[0]); for (let k = 0; k < s[1] * s[0]; k++) this.theta[k] = gauss() * g; }
    this.mu = new Float64Array(this.nIn); this.m2 = new Float64Array(this.nIn); this.cnt = 0; // running input statistics
    this.iter = 0; this.frames = 0; this.eps = [];
  }
  get gen() { return this.iter; }
  std() { return Float64Array.from(this.m2, (v, i) => (this.cnt > 1 ? Math.sqrt(Math.max(v / (this.cnt - 1), 1e-8)) : 1)); }

  act(p, x, mu, sd) { // forward pass on normalised input, outputs clipped to [-1, 1]
    const S = this.sizes; let a = Float64Array.from(x, (v, i) => Math.max(-5, Math.min(5, (v - mu[i]) / sd[i]))), off = 0;
    for (let l = 0; l < S.length - 1; l++) {
      const nI = S[l], nO = S[l + 1], z = new Float64Array(nO), last = l === S.length - 2;
      for (let o = 0; o < nO; o++) {
        let s = p[off + nO * nI + o];
        for (let i = 0; i < nI; i++) s += p[off + o * nI + i] * a[i];
        z[o] = last ? Math.max(-1, Math.min(1, s)) : Math.tanh(s);
      }
      off += nO * (nI + 1); a = z;
    }
    return a;
  }
  rollout(p, seed, mu, sd, record) {
    const g = new this.env.Game(seed); let obs = g.reset(), total = 0, t = 0;
    for (; t < this.env.maxSteps; t++) {
      if (record) record.push(obs);
      const r = g.step(Array.from(this.act(p, obs, mu, sd)));
      total += r.reward; obs = r.obs;
      if (r.done) break;
    }
    this.frames += t + 1;
    return { ret: total, len: t + 1, score: g.score };
  }

  /** One ARS update. Returns the page's report. */
  async next(onProgress) {
    const P = this.P, n = this.n, N = P.dirs, B = Math.min(P.top, N), mu = this.mu, sd = this.std(), states = [], rows = [];
    for (let k = 0; k < N; k++) {
      const d = Float64Array.from({ length: n }, gauss), seed = (Math.random() * 1e9) | 0, plus = new Float64Array(n), minus = new Float64Array(n);
      for (let i = 0; i < n; i++) { plus[i] = this.theta[i] + P.noise * d[i]; minus[i] = this.theta[i] - P.noise * d[i]; }
      const a = this.rollout(plus, seed, mu, sd, states), b = this.rollout(minus, seed, mu, sd, states);
      rows.push({ d, rp: a.ret, rm: b.ret, plus, minus });
      for (const e of [a, b]) { this.eps.push([e.ret, e.len, e.score]); if (this.eps.length > 100) this.eps.shift(); }
      if (onProgress && k % 2 === 1) await onProgress((k + 1) / N);
    }
    // step along the best directions, scaled by the spread of their returns
    rows.sort((x, y) => Math.max(y.rp, y.rm) - Math.max(x.rp, x.rm));
    const use = rows.slice(0, B), rs = use.flatMap(r => [r.rp, r.rm]), rmean = rs.reduce((s, x) => s + x, 0) / rs.length;
    const sR = Math.sqrt(rs.reduce((s, x) => s + (x - rmean) ** 2, 0) / rs.length) || 1;
    for (const r of use) { const c = P.lr / (B * sR) * (r.rp - r.rm); for (let i = 0; i < n; i++) this.theta[i] += c * r.d[i]; }
    // update the input statistics (Welford) with every state seen
    for (const x of states) { this.cnt++; for (let i = 0; i < this.nIn; i++) { const dl = x[i] - mu[i]; mu[i] += dl / this.cnt; this.m2[i] += dl * (x[i] - mu[i]); } }
    this.iter++;
    const all = rows.flatMap(r => [r.rp, r.rm]), mean = all.reduce((s, x) => s + x, 0) / all.length, E = this.eps;
    const tries = rows.slice(0, 3).map(r => (r.rp >= r.rm ? { p: r.plus, fit: r.rp } : { p: r.minus, fit: r.rm }));
    let norm = 0; for (const v of this.theta) norm += v * v;
    return { gen: this.iter - 1, pop: 2 * N, best: Math.max(...all), mean, sd: Math.sqrt(all.reduce((s, x) => s + (x - mean) ** 2, 0) / all.length),
      score: E.length ? Math.max(...E.map(e => e[2])) : 0, species: [], extinct: 0,
      top: [{ net: this.brain().data(), fit: mean }, ...tries.map(t => ({ net: this.brain(t.p).data(), fit: t.fit }))], // the brain itself, then the best tries
      ars: { frames: this.frames, stepSize: P.lr / sR, weightNorm: Math.sqrt(norm), n } };
  }

  /** The brain with the input normalisation folded into its first layer, so it runs on raw game inputs. */
  brain(p = this.theta) {
    const S = this.sizes, mu = this.mu, sd = this.std(), q = Float64Array.from(p), nI = S[0], nO = S[1];
    for (let o = 0; o < nO; o++) {
      let b = q[nO * nI + o];
      for (let i = 0; i < nI; i++) { const w = p[o * nI + i] / sd[i]; q[o * nI + i] = w; b -= w * mu[i]; }
      q[nO * nI + o] = b;
    }
    return mlpNet(S, q, true); // outputs clipped, as in act(); the 5-sigma input clip is dropped here (it rarely matters)
  }

  toJSON() { const a = x => Array.from(x); return { theta: a(this.theta), mu: a(this.mu), m2: a(this.m2), cnt: this.cnt, iter: this.iter, frames: this.frames, eps: this.eps }; }
  static fromJSON(d, P, env) {
    const t = new ARS(P, env);
    if (d.theta.length === t.n) t.theta.set(d.theta);
    t.mu.set(d.mu); t.m2.set(d.m2); Object.assign(t, { cnt: d.cnt, iter: d.iter, frames: d.frames, eps: d.eps || [] });
    return t;
  }
}
