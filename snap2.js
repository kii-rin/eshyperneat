// SNAP2: SNAP plus three ideas borrowed from gradient learning. SNAP itself (snap.js) is unchanged.
//  1. momentum: each lineage remembers the last weight change that worked and keeps nudging that way
//  2. racing: every brain plays one level; only the top share plays the rest (most brains fail fast anyway)
//  3. lifetime learning: after each generation the top few brains get a short PPO training session on their own
//     weights (exploration noise they learn, GAE against a critic shared by the population, clipped updates, Adam).
//     Children inherit the learned weights (Lamarckian).
// Structure (growing, pruning, halves, mirroring), safe mutations, energy and ring neighbourhoods all come from SNAP.
import { SNAP, build } from './snap.js';
import { MLP, Adam } from './ppo.js';

const rnd = Math.random;
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(6.283185 * rnd());
const key = l => l[0] + ':' + l[1];
function solve(A, b) { // Gaussian elimination for the critic's small linear system
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) continue;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => (Math.abs(r[i]) < 1e-12 ? 0 : r[n] / r[i]));
}

export class SNAP2 extends SNAP {
  fresh() { // like SNAP's reflex brain, plus (optional) startHidden neurons split across the two halves
    const g = super.fresh(), Hn = this.P.startHidden || 0;
    for (let h = 0; h < Hn; h++) {
      const id = this.nextId++;
      g.nodes.push({ id, side: h % 2 ? 1 : -1 });
      for (let i = 0; i < this.ni; i++) g.links.push([i, id, gauss() * 0.5]);
      for (let o = 0; o < this.nOut; o++) g.links.push([id, this.ni + o, gauss() * 0.5]);
    }
    return g;
  }
  static copy2(g) { const c = SNAP.copy(g); c.mom = new Map(g.mom || []); c.logStd = g.logStd && g.logStd.slice(); return c; }

  /** A child whose weight change mixes a random direction with the lineage's momentum, then is made safe. */
  child(p, explore) {
    const P = this.P, c = SNAP2.copy2(p);
    c.sigma = Math.max(0.01, Math.min(1, p.sigma * Math.exp(0.3 * gauss())));
    const target = P.safeDiv * explore, ref = p.ref, base = c.links.map(l => l[2]);
    const rand = c.links.map(() => (rnd() < 0.5 ? gauss() : 0)), mom = c.links.map(l => c.mom.get(key(l)) || 0);
    let s = 1, delta = [];
    for (let t = 0; t < 6; t++) {
      delta = rand.map((r, k) => s * (c.sigma * explore * r + P.momentum * mom[k]));
      c.links.forEach((l, k) => { l[2] = Math.max(-8, Math.min(8, base[k] + delta[k])); });
      if (this.divergence(ref, c) <= target) break;
      s *= 0.5; c.safeShrunk = true;
    }
    c.delta = new Map(c.links.map((l, k) => [key(l), delta[k]]));
    const tryOp = op => {
      const before = SNAP.copy(c);
      if (op() === false) return;
      if (this.divergence(ref, c) > 2 * target) { c.nodes = before.nodes; c.links = before.links; }
    };
    if (rnd() < P.addLink * explore) tryOp(() => this.addLink(c));
    if (rnd() < P.addNode * explore) tryOp(() => this.addNode(c));
    if (rnd() < P.delLink) tryOp(() => this.delLink(c));
    if (rnd() < P.mirror) tryOp(() => this.mirror(c));
    return c;
  }

  /** Play one level; records situations for safe mutations. */
  play(g, net, seed, playEpisode, record) {
    const env = this.env, game = new env.Game(seed);
    let k = 0;
    const rec = record ? { reset: () => net.reset(), step: x => { const o = net.step(x); if (++k % 9 === 0 && g.ref.length < 48) g.ref.push([Array.from(x), Array.from(o)]); return o; } } : net;
    const f = playEpisode(game, rec, env.maxSteps);
    return [f, game.score];
  }

  /** Lifetime learning, PPO-style: the brain plays ~tuneSteps frames with its own exploration noise, then gets
   *  tuneEpochs rounds of clipped policy-gradient updates (Adam) on its weights, judged against a critic that the whole
   *  population shares. Kept always (P.tuneKeep = 'always') or only when it then scores better ('better'). */
  tune(g, seeds, playEpisode) {
    const P = this.P, env = this.env, net = build(g, this.nIn, this.nOut), n = net.n, nOut = this.nOut, nI = this.nIn;
    const E = net.edges.length, W = Float64Array.from(net.edges, e => e[2]), inc = Array.from({ length: n }, () => []);
    net.edges.forEach(([a, b], e) => inc[b].push(a, e));
    if (!g.logStd) g.logStd = new Array(nOut).fill(Math.log(P.noise));
    const ls = Float64Array.from(g.logStd), C = this.critic || (this.critic = new MLP([nI, 32, 32, 1], 1));
    if (!this.optC) this.optC = new Adam(C.p.length, P.tuneLr);
    const fwd = x => { // the brain's forward pass with weights W; returns every neuron's value
      const v = new Float64Array(n);
      for (let i = 0; i < nI; i++) v[i] = x[i];
      v[nI] = 1;
      for (const [a, b] of net.groups) for (let k = a; k < b; k++) { let s = 0; const L = inc[k]; for (let j = 0; j < L.length; j += 2) s += v[L[j]] * W[L[j + 1]]; v[k] = Math.tanh(s); }
      return v;
    };
    const LOG2PI = Math.log(2 * Math.PI), logp = (mean, a) => { let l = 0; for (let j = 0; j < nOut; j++) l += -0.5 * ((a[j] - mean[j]) / Math.exp(ls[j])) ** 2 - ls[j] - 0.5 * LOG2PI; return l; };
    // 1. play with noise
    const buf = [];
    let game = null, obs = null;
    while (buf.length < P.tuneSteps) {
      if (!game) { game = new env.Game((rnd() * 1e9) | 0); obs = game.reset(); }
      const v = fwd(obs), mean = v.subarray(n - nOut), a = Array.from(mean, (m, j) => m + Math.exp(ls[j]) * gauss());
      const st = game.step(a.map(x => Math.max(-1, Math.min(1, x))));
      let r = st.reward;
      const cut = !st.done && game.t >= env.maxSteps;
      if (cut) r += P.gamma * C.forward(st.obs).at(-1)[0];
      buf.push({ x: obs, a, lp: logp(mean, a), val: C.forward(obs).at(-1)[0], r, done: st.done || cut });
      obs = st.obs;
      if (st.done || cut) game = null;
    }
    // 2. advantages (GAE) against the shared critic
    const T = buf.length;
    let next = game ? C.forward(obs).at(-1)[0] : 0, gae = 0;
    for (let t = T - 1; t >= 0; t--) {
      const nd = buf[t].done ? 0 : 1, delta = buf[t].r + P.gamma * next * nd - buf[t].val;
      gae = delta + P.gamma * P.lambda * nd * gae;
      buf[t].adv = gae; buf[t].ret = gae + buf[t].val; next = buf[t].val;
    }
    let am = 0, as = 0;
    for (const f of buf) am += f.adv;
    am /= T;
    for (const f of buf) as += (f.adv - am) ** 2;
    as = Math.sqrt(as / T) + 1e-8;
    // 3. clipped updates
    const optW = new Adam(E + nOut, P.tuneLr), theta = new Float64Array(E + nOut), gr = new Float64Array(E + nOut), gC = new Float64Array(C.p.length);
    const idx = Array.from({ length: T }, (_, i) => i), B = 64;
    for (let ep = 0; ep < P.tuneEpochs; ep++) {
      for (let i = T - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      for (let b0 = 0; b0 + B <= T; b0 += B) {
        gr.fill(0); gC.fill(0);
        for (let k = b0; k < b0 + B; k++) {
          const f = buf[idx[k]], v = fwd(f.x), mean = v.subarray(n - nOut), A = (f.adv - am) / as;
          const ratio = Math.exp(logp(mean, f.a) - f.lp), s1 = ratio * A, s2 = Math.max(1 - P.clip, Math.min(1 + P.clip, ratio)) * A;
          const dLp = s1 <= s2 ? -A * ratio / B : 0;
          if (dLp) {
            const dv = new Float64Array(n);
            for (let j = 0; j < nOut; j++) {
              const sd2 = Math.exp(2 * ls[j]), z = f.a[j] - mean[j];
              dv[n - nOut + j] = dLp * z / sd2; gr[E + j] += dLp * (z * z / sd2 - 1);
            }
            for (let gi = net.groups.length - 1; gi >= 0; gi--) { // backprop through the brain
              const [a, b] = net.groups[gi];
              for (let q = a; q < b; q++) {
                const dz = dv[q] * (1 - v[q] * v[q]);
                if (!dz) continue;
                const L = inc[q];
                for (let j = 0; j < L.length; j += 2) { gr[L[j + 1]] += dz * v[L[j]]; dv[L[j]] += dz * W[L[j + 1]]; }
              }
            }
          }
          const cA = C.forward(f.x), cv = cA.at(-1)[0];
          C.backward(cA, [(cv - f.ret) / B], gC);
        }
        theta.set(W); theta.set(ls, E);
        optW.step(theta, gr); this.optC.step(C.p, gC);
        for (let e = 0; e < E; e++) W[e] = Math.max(-8, Math.min(8, theta[e]));
        for (let j = 0; j < nOut; j++) ls[j] = Math.max(-3, Math.min(0, theta[E + j]));
      }
    }
    // 4. write the learned weights back (always, or only if the brain now scores better)
    const cand = SNAP2.copy2(g);
    net.linkIdx.forEach((li, e) => { cand.links[li][2] = W[e]; });
    if (P.tuneKeep === 'better') {
      const cnet = build(cand, this.nIn, this.nOut);
      let fit = 0;
      for (const sd of seeds) fit += this.play(cand, cnet, sd, playEpisode, false)[0];
      if (fit / seeds.length <= g.fit) return false;
      g.fit = fit / seeds.length;
    }
    g.links = cand.links; g.logStd = Array.from(ls); g.learned = true;
    return true;
  }

  async next(onProgress, playEpisode) {
    const P = this.P, base = Math.floor(this.gen / P.newLevelsEvery), N = this.pop.length;
    const seeds = Array.from({ length: P.episodes }, (_, k) => base * 1000 + k + 1), rows = [];
    for (let i = 0; i < N; i++) { // racing, part 1: everyone plays the first level
      const g = this.pop[i], net = build(g, this.nIn, this.nOut);
      g.ref = []; g.learned = false;
      const [f, sc] = this.play(g, net, seeds[0], playEpisode, true);
      g.fit = f; rows.push({ g, net, score: sc, levels: 1 });
      if (onProgress && i % 10 === 9) await onProgress(0.6 * (i + 1) / N);
    }
    rows.sort((a, b) => b.g.fit - a.g.fit);
    const nRace = Math.max(1, Math.round(P.race * N));
    for (const r of rows.slice(0, nRace)) { // part 2: the top share plays the remaining levels
      let f = r.g.fit, sc = r.score;
      for (const s of seeds.slice(1)) { const [f2, s2] = this.play(r.g, r.net, s, playEpisode, false); f += f2; sc = Math.max(sc, s2); }
      r.g.fit = f / seeds.length; r.score = sc; r.levels = seeds.length;
    }
    if (onProgress) await onProgress(0.75);
    // lifetime learning for the best few (judged on all levels)
    const raced = rows.filter(r => r.levels === seeds.length).sort((a, b) => b.g.fit - a.g.fit);
    let tuned = 0;
    for (const r of raced.slice(0, P.tuneTop)) if (this.tune(r.g, seeds, playEpisode)) { tuned++; r.net = build(r.g, this.nIn, this.nOut); }
    if (onProgress) await onProgress(0.95);
    // momentum bookkeeping and stress, then energy
    for (const { g, net } of rows) {
      if (g.parentFit !== undefined) {
        const better = g.fit > g.parentFit + 1e-9;
        g.stuck = better ? 0 : Math.min(20, g.stuck + 1);
        if (g.delta) { // a change that worked becomes the lineage's momentum; otherwise momentum fades
          if (better) g.mom = g.delta; else for (const [k, v] of g.mom) g.mom.set(k, v * 0.5);
        }
      }
      delete g.delta;
      g.adj = g.fit - this.energy(net);
    }
    // report (same shape as SNAP)
    const byFit = rows.slice().sort((a, b) => b.g.adj - a.g.adj), fits = rows.map(r => r.g.fit), mean = fits.reduce((s, f) => s + f, 0) / N;
    const rank = new Map(byFit.map((r, k) => [r.g, k / (N - 1 || 1)])), avg = f => rows.reduce((s, r) => s + f(r), 0) / N;
    const res = { gen: this.gen, pop: N, best: Math.max(...fits), mean, sd: Math.sqrt(fits.reduce((s, f) => s + (f - mean) ** 2, 0) / N),
      score: Math.max(...rows.map(r => r.score)), species: [], extinct: 0,
      top: byFit.filter((r, k, a) => a.findIndex(x => x.g.fit === r.g.fit && x.net.edges.length === r.net.edges.length) === k).slice(0, 4)
        .map(r => ({ net: r.net.data(), fit: r.g.fit })),
      snap: { hidden: avg(r => r.net.nHid), links: avg(r => r.net.edges.length), cross: avg(r => r.net.cross), sigma: avg(r => r.g.sigma),
        bestHidden: byFit[0].net.nHid, bestLinks: byFit[0].net.edges.length, shrunk: this.pop.filter(g => g.safeShrunk).length / N,
        tuned, tuneTop: Math.min(P.tuneTop, raced.length), lr: raced.slice(0, P.tuneTop).reduce((s, r) => s + Math.exp((r.g.logStd || [Math.log(P.noise)])[0]), 0) / Math.max(1, Math.min(P.tuneTop, raced.length)) } };
    // next generation on the ring, as in SNAP
    const R = P.radius, nxt = new Array(N);
    for (let i = 0; i < N; i++) {
      let best = i;
      for (let d = -R; d <= R; d++) { const j = (i + d + N) % N; if (this.pop[j].adj > this.pop[best].adj) best = j; }
      if (best === i) { const keep = SNAP2.copy2(this.pop[i]); keep.parentFit = this.pop[i].fit; keep.stuck = this.pop[i].stuck; nxt[i] = keep; continue; }
      const p = this.pop[best], c = this.child(p, (0.5 + 1.5 * rank.get(p)) * (1 + 0.1 * p.stuck));
      c.parentFit = p.fit;
      nxt[i] = c;
    }
    this.pop = nxt; this.gen++;
    return res;
  }

  toJSON() {
    const C = this.critic, O = this.optC, a = x => Array.from(x);
    return { pop: this.pop.map(({ nodes, links, sigma, stuck, parentFit, mom, logStd }) => ({ nodes, links, sigma, stuck, parentFit, logStd, mom: [...(mom || [])] })),
      gen: this.gen, nextId: this.nextId, critic: C && a(C.p), optC: O && { m: a(O.m), v: a(O.v), t: O.t } };
  }
  static fromJSON(d, P, env) {
    const t = new SNAP2(P, env);
    t.pop = d.pop.map(g => ({ ...g, mom: new Map(g.mom || []), fit: 0, adj: 0 })); t.gen = d.gen; t.nextId = d.nextId;
    if (d.critic) { t.critic = new MLP([env.inputs.length, 32, 32, 1], 1); t.critic.p.set(d.critic); t.optC = new Adam(t.critic.p.length, P.tuneLr); t.optC.m.set(d.optC.m); t.optC.v.set(d.optC.v); t.optC.t = d.optC.t; }
    return t;
  }
}
