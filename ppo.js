// PPO (Proximal Policy Optimization) in plain JavaScript: a small actor-critic network, hand-written backprop, Adam.
// The actor outputs the mean of a Gaussian per game output (std is learned); the critic estimates future reward.
import { Net } from './eshyperneat.js';

// Settings and their defaults: METHODS.ppo in eshyperneat.js.

const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.283185 * Math.random());
const LOG2PI = Math.log(2 * Math.PI);

/** Fully connected net, tanh hidden layers, linear output. All weights and biases live in one array. */
class MLP {
  constructor(sizes, outGain, extra = 0) {
    this.sizes = sizes; this.off = [];
    let n = 0;
    for (let l = 0; l < sizes.length - 1; l++) { this.off.push(n); n += sizes[l + 1] * (sizes[l] + 1); }
    this.nW = n; this.p = new Float64Array(n + extra); // extra: room for the policy's log std
    for (let l = 0; l < sizes.length - 1; l++) {
      const nI = sizes[l], nO = sizes[l + 1], g = (l === sizes.length - 2 ? outGain : 1) / Math.sqrt(nI);
      for (let k = 0; k < nO * nI; k++) this.p[this.off[l] + k] = gauss() * g; // biases start at 0
    }
  }
  forward(x) {
    const p = this.p, acts = [Float64Array.from(x)], L = this.sizes.length - 1;
    for (let l = 0; l < L; l++) {
      const nI = this.sizes[l], nO = this.sizes[l + 1], o0 = this.off[l], a = acts[l], z = new Float64Array(nO);
      for (let o = 0; o < nO; o++) {
        let s = p[o0 + nO * nI + o];
        for (let i = 0; i < nI; i++) s += p[o0 + o * nI + i] * a[i];
        z[o] = l === L - 1 ? s : Math.tanh(s);
      }
      acts.push(z);
    }
    return acts;
  }
  backward(acts, dOut, g) { // adds this sample's gradients into g
    const p = this.p, L = this.sizes.length - 1;
    let d = Float64Array.from(dOut);
    for (let l = L - 1; l >= 0; l--) {
      const nI = this.sizes[l], nO = this.sizes[l + 1], o0 = this.off[l], a = acts[l], out = acts[l + 1];
      if (l < L - 1) for (let o = 0; o < nO; o++) d[o] *= 1 - out[o] * out[o];
      const dIn = new Float64Array(nI);
      for (let o = 0; o < nO; o++) {
        const dz = d[o];
        if (!dz) continue;
        g[o0 + nO * nI + o] += dz;
        for (let i = 0; i < nI; i++) { g[o0 + o * nI + i] += dz * a[i]; dIn[i] += p[o0 + o * nI + i] * dz; }
      }
      d = dIn;
    }
  }
}

class Adam {
  constructor(n, lr) { this.m = new Float64Array(n); this.v = new Float64Array(n); this.t = 0; this.lr = lr; }
  step(p, g, maxNorm = 0.5) {
    let norm = 0;
    for (let k = 0; k < g.length; k++) norm += g[k] * g[k];
    const sc = Math.min(1, maxNorm / (Math.sqrt(norm) + 1e-8)), b1 = 0.9, b2 = 0.999;
    this.t++;
    const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    for (let k = 0; k < g.length; k++) {
      const gk = g[k] * sc;
      this.m[k] = b1 * this.m[k] + (1 - b1) * gk; this.v[k] = b2 * this.v[k] + (1 - b2) * gk * gk;
      p[k] -= this.lr * (this.m[k] / c1) / (Math.sqrt(this.v[k] / c2) + 1e-5);
    }
  }
}

export class PPO {
  constructor(P, env) {
    this.P = P; this.env = env; this.nIn = env.inputs.length; this.nOut = env.outputs.length;
    const h = P.hidden;
    this.actor = new MLP([this.nIn, h, h, this.nOut], 0.01, this.nOut);
    this.actor.p.fill(P.logStd0, this.actor.nW);
    this.critic = new MLP([this.nIn, h, h, 1], 1);
    this.optA = new Adam(this.actor.p.length, P.lr); this.optC = new Adam(this.critic.p.length, P.lr);
    this.iter = 0; this.total = 0; this.eps = []; // last 100 finished episodes: [return, length, score]
    this.game = null;
  }
  get gen() { return this.iter; }
  logStd(j) { return this.actor.p[this.actor.nW + j]; }
  newGame() { this.game = new this.env.Game((Math.random() * 1e9) | 0); this.obs = this.game.reset(); this.epRet = 0; }

  /** One PPO iteration: play `steps` frames, then learn from them. Returns the page's report. */
  async next(onProgress) {
    const P = this.P, T = P.steps, nO = this.nOut, t0 = performance.now(), A = this.actor, C = this.critic;
    const buf = { obs: [], act: [], lp: [], val: [], rew: new Float64Array(T), done: new Uint8Array(T) };
    if (!this.game) this.newGame();
    for (let t = 0; t < T; t++) {
      const mean = A.forward(this.obs).at(-1), a = new Float64Array(nO);
      let lp = 0;
      for (let j = 0; j < nO; j++) {
        const ls = this.logStd(j), sd = Math.exp(ls);
        a[j] = mean[j] + sd * gauss();
        lp += -0.5 * ((a[j] - mean[j]) / sd) ** 2 - ls - 0.5 * LOG2PI;
      }
      const v = C.forward(this.obs).at(-1)[0];
      const r = this.game.step(Array.from(a, x => Math.max(-1, Math.min(1, x))));
      buf.obs.push(this.obs); buf.act.push(a); buf.lp.push(lp); buf.val.push(v);
      let rew = r.reward;
      this.epRet += r.reward; this.obs = r.obs;
      const cut = !r.done && this.game.t >= this.env.maxSteps; // out of time, not a crash: the future still had value
      if (cut) rew += P.gamma * C.forward(this.obs).at(-1)[0];
      buf.rew[t] = rew; buf.done[t] = r.done || cut ? 1 : 0;
      if (r.done || cut) {
        this.eps.push([this.epRet, this.game.t, this.game.score]);
        if (this.eps.length > 100) this.eps.shift();
        this.newGame();
      }
      if (onProgress && t % 512 === 511) await onProgress(0.5 * (t + 1) / T);
    }
    // advantages with GAE
    const adv = new Float64Array(T), ret = new Float64Array(T);
    let next = C.forward(this.obs).at(-1)[0], gae = 0;
    for (let t = T - 1; t >= 0; t--) {
      const nd = 1 - buf.done[t], delta = buf.rew[t] + P.gamma * next * nd - buf.val[t];
      gae = delta + P.gamma * P.lambda * nd * gae;
      adv[t] = gae; ret[t] = gae + buf.val[t]; next = buf.val[t];
    }
    let am = 0, as = 0;
    for (const x of adv) am += x;
    am /= T;
    for (const x of adv) as += (x - am) ** 2;
    as = Math.sqrt(as / T) + 1e-8;
    // learn
    const idx = Array.from({ length: T }, (_, i) => i), gA = new Float64Array(A.p.length), gC = new Float64Array(C.p.length);
    let pgLoss = 0, vLoss = 0, kl = 0, clipped = 0, n = 0;
    for (let ep = 0; ep < P.epochs; ep++) {
      for (let i = T - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      for (let b = 0; b + P.batch <= T; b += P.batch) {
        gA.fill(0); gC.fill(0);
        for (let k = b; k < b + P.batch; k++) {
          const i = idx[k], acts = A.forward(buf.obs[i]), mean = acts.at(-1), a = buf.act[i], Ad = (adv[i] - am) / as;
          let lp = 0;
          for (let j = 0; j < nO; j++) { const ls = this.logStd(j); lp += -0.5 * ((a[j] - mean[j]) / Math.exp(ls)) ** 2 - ls - 0.5 * LOG2PI; }
          const ratio = Math.exp(lp - buf.lp[i]), s1 = ratio * Ad, s2 = Math.max(1 - P.clip, Math.min(1 + P.clip, ratio)) * Ad;
          pgLoss -= Math.min(s1, s2); kl += buf.lp[i] - lp; n++;
          if (Math.abs(ratio - 1) > P.clip) clipped++;
          const dLp = s1 <= s2 ? -Ad * ratio / P.batch : 0, dMean = new Float64Array(nO); // d(loss)/d(log prob)
          for (let j = 0; j < nO; j++) {
            const sd2 = Math.exp(2 * this.logStd(j)), z = a[j] - mean[j];
            dMean[j] = dLp * z / sd2;
            gA[A.nW + j] += dLp * (z * z / sd2 - 1) - P.entCoef / P.batch;
          }
          A.backward(acts, dMean, gA);
          const cActs = C.forward(buf.obs[i]), v = cActs.at(-1)[0];
          vLoss += 0.5 * (v - ret[i]) ** 2;
          C.backward(cActs, [(v - ret[i]) / P.batch], gC);
        }
        this.optA.step(A.p, gA); this.optC.step(C.p, gC);
        for (let j = 0; j < nO; j++) A.p[A.nW + j] = Math.max(-3, Math.min(1, A.p[A.nW + j]));
      }
      if (onProgress) await onProgress(0.5 + 0.5 * (ep + 1) / P.epochs);
    }
    let ev = 0, rv = 0, rm = 0; // explained variance of the critic
    for (const x of ret) rm += x;
    rm /= T;
    for (let t = 0; t < T; t++) { rv += (ret[t] - rm) ** 2; ev += (ret[t] - buf.val[t]) ** 2; }
    this.iter++; this.total += T;
    const E = this.eps, rets = E.map(e => e[0]), mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
    let ent = 0;
    for (let j = 0; j < nO; j++) ent += this.logStd(j) + 0.5 * (1 + LOG2PI);
    const secs = (performance.now() - t0) / 1000;
    return {
      gen: this.iter - 1, best: rets.length ? Math.max(...rets) : 0, mean: mean(rets), sd: 0, pop: E.length,
      score: E.length ? Math.max(...E.map(e => e[2])) : 0, species: [], extinct: 0,
      top: [{ net: this.brain().data(), fit: mean(rets) }],
      ppo: { ep_len_mean: mean(E.map(e => e[1])), ep_rew_mean: mean(rets), fps: Math.round(T / secs), iterations: this.iter,
        total_timesteps: this.total, approx_kl: kl / n, clip_fraction: clipped / n, entropy_loss: -ent,
        explained_variance: rv ? 1 - ev / rv : 0, learning_rate: P.lr, policy_gradient_loss: pgLoss / n,
        std: Math.exp(this.logStd(0)), value_loss: vLoss / n, n_episodes: E.length },
    };
  }

  /** The actor as a drawable, runnable brain (it plays with the mean action, no noise). */
  brain() {
    const A = this.actor, [nI, h1, h2, nO] = A.sizes, ni = nI + 1, pos = [], edges = [];
    const spread = (k, K, m) => (K === 1 ? 0 : -m + 2 * m * k / (K - 1));
    for (let i = 0; i < ni; i++) pos.push([spread(i, ni, 1), -1]);
    for (let k = 0; k < h1; k++) pos.push([spread(k, h1, 0.85), -0.35]);
    for (let k = 0; k < h2; k++) pos.push([spread(k, h2, 0.85), 0.35]);
    for (let o = 0; o < nO; o++) pos.push([spread(o, nO, 1), 1]);
    const layerStart = [0, ni, ni + h1, ni + h1 + h2];
    for (let l = 0; l < 3; l++) {
      const sI = A.sizes[l], sO = A.sizes[l + 1], o0 = A.off[l], from = l === 0 ? 0 : layerStart[l], to = layerStart[l + 1];
      for (let o = 0; o < sO; o++) {
        for (let i = 0; i < sI; i++) edges.push([from + i, to + o, A.p[o0 + o * sI + i]]);
        edges.push([nI, to + o, A.p[o0 + sO * sI + o]]); // bias neuron
      }
    }
    return new Net({ n: pos.length, nIn: nI, nOut: nO, edges, groups: [[ni, ni + h1], [ni + h1, ni + h1 + h2], [ni + h1 + h2, pos.length]],
      pos, nHid: h1 + h2, linearOut: true });
  }

  toJSON() {
    const a = x => Array.from(x);
    return { actor: a(this.actor.p), critic: a(this.critic.p), optA: { m: a(this.optA.m), v: a(this.optA.v), t: this.optA.t },
      optC: { m: a(this.optC.m), v: a(this.optC.v), t: this.optC.t }, iter: this.iter, total: this.total, eps: this.eps };
  }
  static fromJSON(d, P, env) {
    const t = new PPO(P, env);
    t.actor.p.set(d.actor); t.critic.p.set(d.critic);
    for (const [o, s] of [[t.optA, d.optA], [t.optC, d.optC]]) { o.m.set(s.m); o.v.set(s.v); o.t = s.t; }
    Object.assign(t, { iter: d.iter, total: d.total, eps: d.eps });
    return t;
  }
}
