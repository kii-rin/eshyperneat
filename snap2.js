// SNAP2: SNAP plus three ideas borrowed from gradient learning. SNAP itself (snap.js) is unchanged.
//  1. momentum: each lineage remembers the last weight change that worked and keeps nudging that way
//  2. racing: every brain plays one level; only the top share plays the rest (most brains fail fast anyway)
//  3. lifetime learning: after each generation the top few brains play a few noisy runs, a PPO-style policy-gradient
//     step adjusts their weights from those frames (normalised advantages, credit per frame), and the change is kept
//     only if the brain then scores better on its levels. Children inherit the learned weights (Lamarckian).
// Structure (growing, pruning, halves, mirroring), safe mutations, energy and ring neighbourhoods all come from SNAP.
import { SNAP, build } from './snap.js';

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
  static copy2(g) { const c = SNAP.copy(g); c.mom = new Map(g.mom || []); c.lr = g.lr; return c; }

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

  /** Lifetime learning: noisy runs, a policy-gradient step on the brain's own weights, kept only if it scores better. */
  tune(g, seeds, playEpisode) {
    const P = this.P, env = this.env, net = build(g, this.nIn, this.nOut), n = net.n, nOut = this.nOut, sd = P.noise;
    const inc = Array.from({ length: n }, () => []); // incoming edges per neuron, with edge index
    net.edges.forEach(([a, b, w], e) => inc[b].push([a, w, e]));
    const frames = [];
    for (let r = 0; r < P.tuneRuns; r++) { // noisy runs: the brain's output plus Gaussian exploration
      const game = new env.Game((rnd() * 1e9) | 0), ep = [];
      net.reset();
      let obs = game.reset();
      for (let t = 0; t < env.maxSteps; t++) {
        const out = net.step(obs), eps = Array.from({ length: nOut }, gauss);
        const st = game.step(Array.from(out, (o, j) => Math.max(-1, Math.min(1, o + sd * eps[j]))));
        ep.push({ v: Float64Array.from(net.val), eps, r: st.reward, x: [...obs, 1] });
        obs = st.obs;
        if (st.done) break;
      }
      let G = 0; // returns-to-go
      for (let t = ep.length - 1; t >= 0; t--) { G = ep[t].r + P.gamma * G; ep[t].G = G; }
      frames.push(...ep);
    }
    if (frames.length < 2) return false;
    // a small critic, like PPO's: a linear guess of the future reward from the situation (ridge regression),
    // so each frame is judged against what was expected there, not against the average of the whole run
    const d = frames[0].x.length, XtX = Array.from({ length: d }, (_, i) => Float64Array.from({ length: d }, (_, j) => (i === j ? 1 : 0))), XtG = new Float64Array(d);
    for (const f of frames) for (let i = 0; i < d; i++) { XtG[i] += f.x[i] * f.G; for (let j = 0; j < d; j++) XtX[i][j] += f.x[i] * f.x[j]; }
    const wv = solve(XtX, XtG);
    for (const f of frames) { let p = 0; for (let i = 0; i < d; i++) p += wv[i] * f.x[i]; f.A = f.G - p; }
    let m = 0, v = 0;
    for (const f of frames) m += f.A;
    m /= frames.length;
    for (const f of frames) v += (f.A - m) ** 2;
    const s = Math.sqrt(v / frames.length) + 1e-8, grad = new Float64Array(net.edges.length);
    for (const f of frames) { // backprop d(log prob)/d(weights) through the network, weighted by the advantage
      const A = (f.A - m) / s, dv = new Float64Array(n);
      for (let j = 0; j < nOut; j++) dv[n - nOut + j] = A * f.eps[j] / sd;
      for (let gi = net.groups.length - 1; gi >= 0; gi--) {
        const [a, b] = net.groups[gi];
        for (let k = a; k < b; k++) {
          const dz = dv[k] * (1 - f.v[k] * f.v[k]);
          if (!dz) continue;
          for (const [src, w, e] of inc[k]) { grad[e] += dz * f.v[src]; dv[src] += dz * w; }
        }
      }
    }
    let gmax = 0;
    for (const x of grad) gmax = Math.max(gmax, Math.abs(x));
    if (!gmax) return false;
    const lr = g.lr ?? P.tuneLr; // try two step sizes (the biggest weight change is the step), keep the better
    let best = null;
    for (const step of [lr, lr * 0.3]) {
      const cand = SNAP2.copy2(g);
      net.linkIdx.forEach((li, e) => { cand.links[li][2] = Math.max(-8, Math.min(8, cand.links[li][2] + step * grad[e] / gmax)); });
      const cnet = build(cand, this.nIn, this.nOut);
      let fit = 0;
      for (const sd2 of seeds) fit += this.play(cand, cnet, sd2, playEpisode, false)[0];
      fit /= seeds.length;
      if (!best || fit > best.fit) best = { cand, fit, step };
    }
    if (best.fit > g.fit) { // keep the learned weights
      g.links = best.cand.links; g.fit = best.fit; g.lr = Math.min(0.5, best.step * 1.5); g.learned = true;
      return true;
    }
    g.lr = Math.max(0.005, lr * 0.5);
    return false;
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
        tuned, tuneTop: Math.min(P.tuneTop, raced.length), lr: raced.slice(0, P.tuneTop).reduce((s, r) => s + (r.g.lr ?? P.tuneLr), 0) / Math.max(1, Math.min(P.tuneTop, raced.length)) } };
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
    return { pop: this.pop.map(({ nodes, links, sigma, stuck, parentFit, mom, lr }) => ({ nodes, links, sigma, stuck, parentFit, lr, mom: [...(mom || [])] })),
      gen: this.gen, nextId: this.nextId };
  }
  static fromJSON(d, P, env) {
    const t = new SNAP2(P, env);
    t.pop = d.pop.map(g => ({ ...g, mom: new Map(g.mom || []), fit: 0, adj: 0 })); t.gen = d.gen; t.nextId = d.nextId;
    return t;
  }
}
