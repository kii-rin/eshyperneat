// SAC (Soft Actor-Critic, Haarnoja et al. 2018) in plain JavaScript.
// Off-policy: every frame played goes into a replay memory and is learned from many times. Two critics estimate
// the value of an action (the smaller one is trusted), slow-moving target copies keep the targets steady, and the
// actor is a tanh-squashed Gaussian whose randomness (entropy) is tuned automatically.
import { mlpNet } from './eshyperneat.js';
import { MLP, Adam } from './ppo.js';

// Settings and their defaults: METHODS.sac in eshyperneat.js.

const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.283185 * Math.random());
const LOG2PI = Math.log(2 * Math.PI);

export class SAC {
  constructor(P, env) {
    this.P = P; this.env = env; const nI = this.nIn = env.inputs.length, nO = this.nOut = env.outputs.length, h = P.hidden;
    this.actor = new MLP([nI, h, h, 2 * nO], 0.1); // outputs: means, then log stds
    this.q = [new MLP([nI + nO, h, h, 1], 1), new MLP([nI + nO, h, h, 1], 1)];
    this.qt = this.q.map(c => { const t = new MLP(c.sizes, 1); t.p.set(c.p); return t; });
    this.optA = new Adam(this.actor.p.length, P.lr); this.optQ = this.q.map(c => new Adam(c.p.length, P.lr));
    this.logAlpha = Math.log(P.alpha0); this.optAl = new Adam(1, P.lr);
    const M = this.cap = P.memory; // replay memory (ring buffer)
    this.S = new Float32Array(M * nI); this.A = new Float32Array(M * nO); this.R = new Float32Array(M); this.S2 = new Float32Array(M * nI); this.D = new Uint8Array(M);
    this.size = 0; this.ptr = 0; this.total = 0; this.updates = 0; this.iter = 0; this.eps = []; this.game = null; this.stats = {};
  }
  get gen() { return this.iter; }
  newGame() { this.game = new this.env.Game((Math.random() * 1e9) | 0); this.obs = this.game.reset(); this.epRet = 0; }

  sample(s) { // reparameterised action: returns { acts, a, u, eps, ls, logp }
    const nO = this.nOut, acts = this.actor.forward(s), out = acts.at(-1), a = new Float64Array(nO), eps = new Float64Array(nO), ls = new Float64Array(nO);
    let logp = 0;
    for (let j = 0; j < nO; j++) {
      ls[j] = Math.max(-5, Math.min(2, out[nO + j])); eps[j] = gauss();
      const u = out[j] + Math.exp(ls[j]) * eps[j]; a[j] = Math.tanh(u);
      logp += -0.5 * eps[j] * eps[j] - ls[j] - 0.5 * LOG2PI - Math.log(1 - a[j] * a[j] + 1e-6);
    }
    return { acts, a, eps, ls, logp };
  }
  qIn(s, a) { const x = new Float64Array(this.nIn + this.nOut); x.set(s); x.set(a, this.nIn); return x; }

  update() {
    const P = this.P, B = P.batch, nI = this.nIn, nO = this.nOut, alpha = Math.exp(this.logAlpha);
    const gQ = this.q.map(c => new Float64Array(c.p.length)), gA = new Float64Array(this.actor.p.length);
    let qLoss = 0, aLoss = 0, alGrad = 0, ent = 0;
    for (let b = 0; b < B; b++) {
      const k = Math.floor(Math.random() * this.size), s = this.S.subarray(k * nI, k * nI + nI), s2 = this.S2.subarray(k * nI, k * nI + nI);
      const a = this.A.subarray(k * nO, k * nO + nO), r = this.R[k], d = this.D[k];
      // critics: y = r + γ (min target Q(s', a') − α log π(a'|s'))
      const nx = this.sample(s2), x2 = this.qIn(s2, nx.a);
      const qn = Math.min(this.qt[0].forward(x2).at(-1)[0], this.qt[1].forward(x2).at(-1)[0]);
      const y = r + P.gamma * (1 - d) * (qn - alpha * nx.logp), x = this.qIn(s, a);
      for (let c = 0; c < 2; c++) { const acts = this.q[c].forward(x), v = acts.at(-1)[0]; qLoss += 0.5 * (v - y) ** 2; this.q[c].backward(acts, [(v - y) / B], gQ[c]); }
      // actor: minimise α log π(a|s) − min Q(s, a) through the sampled action
      const cur = this.sample(s), xa = this.qIn(s, cur.a), qa = this.q.map(c => c.forward(xa)), v0 = qa[0].at(-1)[0], v1 = qa[1].at(-1)[0];
      const c = v0 <= v1 ? 0 : 1, dx = this.q[c].backward(qa[c], [1], new Float64Array(this.q[c].p.length)); // dQ/d(input); its gradient is thrown away
      const out = cur.acts.at(-1), dOut = new Float64Array(2 * nO);
      for (let j = 0; j < nO; j++) {
        const aj = cur.a[j], du = alpha * 2 * aj - dx[nI + j] * (1 - aj * aj), sd = Math.exp(cur.ls[j]);
        dOut[j] = du / B;
        const raw = out[nO + j]; dOut[nO + j] = raw > -5 && raw < 2 ? (-alpha + du * sd * cur.eps[j]) / B : 0;
      }
      this.actor.backward(cur.acts, dOut, gA);
      aLoss += alpha * cur.logp - Math.min(v0, v1); ent -= cur.logp;
      alGrad += -(cur.logp - nO) / B; // target entropy = −(number of outputs)
    }
    this.optQ.forEach((o, c) => o.step(this.q[c].p, gQ[c], 10)); this.optA.step(this.actor.p, gA, 10);
    const pa = [this.logAlpha]; this.optAl.step(pa, [alGrad], 10); this.logAlpha = Math.max(-10, Math.min(2, pa[0]));
    for (let c = 0; c < 2; c++) { const t = this.qt[c].p, p = this.q[c].p; for (let i = 0; i < t.length; i++) t[i] += P.tau * (p[i] - t[i]); }
    this.updates++;
    this.stats = { critic_loss: qLoss / (2 * B), actor_loss: aLoss / B, ent_coef: alpha, entropy: ent / B };
  }

  /** One round: play `steps` frames (learning as it goes), then report. */
  async next(onProgress) {
    const P = this.P, nI = this.nIn, nO = this.nOut, T = P.steps, t0 = performance.now();
    if (!this.game) this.newGame();
    for (let t = 0; t < T; t++) {
      const a = this.total < P.startSteps ? Float64Array.from({ length: nO }, () => 2 * Math.random() - 1) : this.sample(this.obs).a;
      const r = this.game.step(Array.from(a)), cut = !r.done && this.game.t >= this.env.maxSteps, k = this.ptr;
      this.S.set(this.obs, k * nI); this.A.set(a, k * nO); this.R[k] = r.reward; this.S2.set(r.obs, k * nI); this.D[k] = r.done ? 1 : 0; // out of time is not an end
      this.ptr = (k + 1) % this.cap; this.size = Math.min(this.size + 1, this.cap); this.total++;
      this.epRet += r.reward; this.obs = r.obs;
      if (r.done || cut) { this.eps.push([this.epRet, this.game.t, this.game.score]); if (this.eps.length > 100) this.eps.shift(); this.newGame(); }
      if (this.size >= P.batch && this.total >= P.startSteps && t % P.updateEvery === 0) this.update();
      if (onProgress && t % 50 === 49) await onProgress((t + 1) / T);
    }
    this.iter++;
    const E = this.eps, rets = E.map(e => e[0]), mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
    return { gen: this.iter - 1, best: rets.length ? Math.max(...rets) : 0, mean: mean(rets), sd: 0, pop: E.length,
      score: E.length ? Math.max(...E.map(e => e[2])) : 0, species: [], extinct: 0,
      top: [{ net: this.brain().data(), fit: mean(rets) }],
      sac: { total_timesteps: this.total, n_updates: this.updates, fps: Math.round(T / ((performance.now() - t0) / 1000)), ep_rew_mean: mean(rets),
        ep_len_mean: mean(E.map(e => e[1])), ...this.stats } };
  }

  /** The actor's mean action through tanh, as a drawable brain (plays without noise). */
  brain() {
    const S = this.actor.sizes, nO = this.nOut, L = S.length - 1, p = this.actor.p, off = this.actor.off[L - 1], nI = S[L - 1];
    const q = new Float64Array(off + nO * (nI + 1));
    q.set(p.subarray(0, off + nO * nI)); // hidden layers, then the mean rows of the last layer
    for (let o = 0; o < nO; o++) q[off + nO * nI + o] = p[off + 2 * nO * nI + o]; // mean biases
    return mlpNet([...S.slice(0, L), nO], q, false);
  }

  toJSON() { // the replay memory is not saved (it refills quickly)
    const a = x => Array.from(x), o = x => ({ m: a(x.m), v: a(x.v), t: x.t });
    return { actor: a(this.actor.p), q: this.q.map(c => a(c.p)), qt: this.qt.map(c => a(c.p)), optA: o(this.optA), optQ: this.optQ.map(o), optAl: o(this.optAl),
      logAlpha: this.logAlpha, total: this.total, updates: this.updates, iter: this.iter, eps: this.eps };
  }
  static fromJSON(d, P, env) {
    const t = new SAC(P, env), set = (x, s) => { x.m.set(s.m); x.v.set(s.v); x.t = s.t; };
    t.actor.p.set(d.actor); d.q.forEach((p, c) => t.q[c].p.set(p)); d.qt.forEach((p, c) => t.qt[c].p.set(p));
    set(t.optA, d.optA); d.optQ.forEach((s, c) => set(t.optQ[c], s)); set(t.optAl, d.optAl);
    Object.assign(t, { logAlpha: d.logAlpha, total: d.total, updates: d.updates, iter: d.iter, eps: d.eps }); // total > startSteps: no second random warm-up
    return t;
  }
}
