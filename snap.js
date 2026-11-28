// SNAP: Self-tuning NEAT with Adaptive Pruning. Our own method, built from proven pieces:
//  - networks start as reflexes (inputs wired straight to outputs) and grow or shrink by mutation; no crossover
//  - each brain carries its own mutation step size (sigma), inherited with small random changes (self-adaptation)
//  - exploration follows rank and stress: top brains' children change little, weak or stuck lineages explore more
//  - safe mutations: a child's decisions are compared with its parent's on situations the parent saw,
//    and the change is shrunk until they differ only a little (no extra game runs needed)
//  - energy cost: neurons, links, links crossing between the two halves, and long paths cost a little fitness,
//    so the smallest brain that works wins; links and unused neurons can be deleted
//  - two halves: hidden neurons live in a left or right half; a mirror mutation copies a neuron to the other half
//    without changing behaviour, then the copies drift apart (gene duplication)
//  - neighbourhoods: the population sits on a ring; each brain only competes with its neighbours, and children
//    are born in place, so good ideas spread gradually and different neighbourhoods keep different solutions
import { Net } from './eshyperneat.js';

const rnd = Math.random, ri = n => Math.floor(rnd() * n);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(6.283185 * rnd());

/** Genome -> brain. Hidden neurons are ordered by depth (for running) and placed by half (for drawing). */
export function build(g, nIn, nOut) { // also used by SNAP2
  const ni = nIn + 1, side = new Map(g.nodes.map(n => [n.id, n.side])), depth = new Map([...Array(ni).keys()].map(i => [i, 0]));
  for (let it = 0; it <= g.nodes.length; it++) {
    let changed = false;
    for (const [a, b] of g.links) if (depth.has(a) && side.has(b) && !(depth.get(b) >= depth.get(a) + 1)) { depth.set(b, depth.get(a) + 1); changed = true; }
    if (!changed) break;
  }
  const hid = g.nodes.map(n => n.id).filter(id => depth.has(id)).sort((a, b) => depth.get(a) - depth.get(b) || a - b);
  const maxD = Math.max(1, ...hid.map(id => depth.get(id))), index = new Map(), pos = [];
  const spread = (k, K, m) => (K === 1 ? 0 : -m + 2 * m * k / (K - 1));
  for (let i = 0; i < ni; i++) { index.set(i, pos.length); pos.push([spread(i, ni, 1), -1]); }
  const perSide = { '-1': hid.filter(id => side.get(id) === -1), 1: hid.filter(id => side.get(id) === 1) };
  for (const id of hid) { // running order by depth; drawn in its half (top or bottom band)
    const s = side.get(id), L = perSide[s], k = L.indexOf(id);
    index.set(id, pos.length);
    pos.push([s * (0.25 + 0.6 * (L.length === 1 ? 0.5 : k / (L.length - 1))), -0.8 + 1.6 * depth.get(id) / (maxD + 1)]);
  }
  for (let o = 0; o < nOut; o++) { index.set(ni + o, pos.length); pos.push([spread(o, nOut, 1), 1]); }
  const linkIdx = g.links.map((l, k) => k).filter(k => index.has(g.links[k][0]) && index.has(g.links[k][1])); // edge -> genome link
  const edges = linkIdx.map(k => [index.get(g.links[k][0]), index.get(g.links[k][1]), g.links[k][2]]);
  const groups = [];
  let a = ni;
  for (let j = 1; j <= hid.length; j++)
    if (j === hid.length || depth.get(hid[j]) !== depth.get(hid[j - 1])) { groups.push([a, ni + j]); a = ni + j; }
  groups.push([ni + hid.length, pos.length]);
  let outDepth = 1; // longest path into an output, in links
  for (const [s, t] of g.links) if (t >= ni && t < ni + nOut && depth.has(s)) outDepth = Math.max(outDepth, depth.get(s) + 1);
  const net = new Net({ n: pos.length, nIn, nOut, edges, groups, pos, nHid: hid.length, linearOut: !!g.linearOut }); // linearOut: SNAP2's planted learners
  net.pathLen = outDepth; net.halves = true; net.linkIdx = linkIdx; // the brain view draws the two halves
  net.cross = g.links.filter(([s, t]) => side.has(s) && side.has(t) && side.get(s) !== side.get(t)).length;
  return net;
}

export class SNAP {
  constructor(P, env) {
    this.P = P; this.env = env; this.nIn = env.inputs.length; this.nOut = env.outputs.length;
    this.ni = this.nIn + 1; this.nextId = this.ni + this.nOut; this.gen = 0;
    this.pop = Array.from({ length: P.pop }, () => this.fresh());
    this.stats = {};
  }
  fresh() { // a reflex brain: every input (and the bias) wired straight to every output
    const links = [];
    for (let i = 0; i < this.ni; i++) for (let o = 0; o < this.nOut; o++) links.push([i, this.ni + o, gauss()]);
    return { nodes: [], links, sigma: this.P.sigma0, stuck: 0, fit: 0, adj: 0 };
  }
  isHidden(g, id) { return g.nodes.some(n => n.id === id); }
  hasPath(g, from, to) {
    const stack = [from], seen = new Set();
    while (stack.length) {
      const n = stack.pop();
      if (n === to) return true;
      if (seen.has(n)) continue;
      seen.add(n);
      for (const l of g.links) if (l[0] === n) stack.push(l[1]);
    }
    return false;
  }
  energy(net) { // the cost of running this brain
    const P = this.P;
    return P.costNode * net.nHid + P.costLink * net.edges.length + P.costCross * net.cross + P.costPath * (net.pathLen - 1);
  }
  static copy(g) { return { nodes: g.nodes.map(n => ({ ...n })), links: g.links.map(l => l.slice()), sigma: g.sigma, stuck: g.stuck, fit: 0, adj: 0, ...(g.linearOut ? { linearOut: true } : {}) }; }

  /** How differently would the child act? Mean output change on the parent's recorded situations. */
  divergence(parentOut, child) {
    if (!parentOut) return 0;
    const net = build(child, this.nIn, this.nOut);
    let d = 0, n = 0;
    for (const [x, y] of parentOut) {
      net.reset();
      const o = net.step(x);
      for (let j = 0; j < o.length; j++) { d += Math.abs(o[j] - y[j]); n++; }
    }
    return d / (n || 1);
  }

  /** Make one child of parent p. explore: 0.5 (top brain) .. ~3 (weak, stuck lineage). */
  child(p, explore) {
    const P = this.P, c = SNAP.copy(p);
    c.sigma = Math.max(0.01, Math.min(1, p.sigma * Math.exp(0.3 * gauss()))); // self-adaptive step size
    const target = P.safeDiv * explore, ref = p.ref; // ref: the parent's [input, output] samples
    // weights: random direction, then shrink until the child acts close enough to the parent
    const dir = c.links.map(() => (rnd() < 0.5 ? gauss() : 0));
    const base = c.links.map(l => l[2]);
    let scale = c.sigma * explore;
    for (let t = 0; t < 6; t++) {
      c.links.forEach((l, k) => { l[2] = Math.max(-8, Math.min(8, base[k] + scale * dir[k])); });
      const d = this.divergence(ref, c);
      if (d <= target) break;
      scale *= 0.5; c.safeShrunk = true;
    }
    // structure: each change is kept only if it does not change behaviour too much
    const tryOp = op => {
      const before = SNAP.copy(c);
      if (op() === false) return;
      if (this.divergence(ref, c) > 2 * target) { c.nodes = before.nodes; c.links = before.links; c.safeRejected = true; }
    };
    if (rnd() < P.addLink * explore) tryOp(() => this.addLink(c));
    if (rnd() < P.addNode * explore) tryOp(() => this.addNode(c));
    if (rnd() < P.delLink) tryOp(() => this.delLink(c));
    if (rnd() < P.mirror) tryOp(() => this.mirror(c));
    return c;
  }
  addLink(g) {
    const hid = g.nodes.map(n => n.id), outs = Array.from({ length: this.nOut }, (_, o) => this.ni + o);
    const src = [...Array(this.ni).keys(), ...hid], tgt = [...hid, ...outs];
    for (let t = 0; t < 20; t++) {
      const a = src[ri(src.length)], b = tgt[ri(tgt.length)];
      if (a === b || g.links.some(l => l[0] === a && l[1] === b) || this.hasPath(g, b, a)) continue;
      g.links.push([a, b, gauss() * g.sigma]);
      return;
    }
    return false;
  }
  addNode(g) { // split a link; the new neuron joins the half of its neighbours, or a random half
    if (!g.links.length) return false;
    const k = ri(g.links.length), [a, b, w] = g.links[k], sa = g.nodes.find(n => n.id === a), sb = g.nodes.find(n => n.id === b);
    const side = (sa || sb) ? (sa || sb).side : (rnd() < 0.5 ? -1 : 1), id = this.nextId++;
    g.nodes.push({ id, side });
    g.links.splice(k, 1, [a, id, 1], [id, b, w]);
  }
  delLink(g) { // remove a link, then any hidden neuron left with no way in or out
    if (g.links.length <= 1) return false;
    g.links.splice(ri(g.links.length), 1);
    for (let changed = true; changed;) {
      changed = false;
      for (const n of g.nodes.slice()) {
        if (!g.links.some(l => l[1] === n.id) || !g.links.some(l => l[0] === n.id)) {
          g.nodes = g.nodes.filter(m => m !== n); g.links = g.links.filter(l => l[0] !== n.id && l[1] !== n.id); changed = true;
        }
      }
    }
  }
  mirror(g) { // copy a neuron to the other half; both keep half the outgoing strength, so behaviour is unchanged
    if (!g.nodes.length) return false;
    const n = g.nodes[ri(g.nodes.length)], id = this.nextId++;
    g.nodes.push({ id, side: -n.side });
    for (const l of g.links.slice()) {
      if (l[1] === n.id) g.links.push([l[0], id, l[2]]);
      if (l[0] === n.id) { l[2] /= 2; g.links.push([id, l[1], l[2]]); }
    }
  }

  /** One generation on the ring. */
  async next(onProgress, playEpisode) {
    const P = this.P, env = this.env, base = Math.floor(this.gen / P.newLevelsEvery);
    const seeds = Array.from({ length: P.episodes }, (_, k) => base * 1000 + k + 1), N = this.pop.length, rows = [];
    for (let i = 0; i < N; i++) {
      const g = this.pop[i], net = build(g, this.nIn, this.nOut), seen = [];
      let k = 0;
      const rec = { reset: () => net.reset(), step: x => { const o = net.step(x); if (++k % 9 === 0 && seen.length < 48) seen.push([Array.from(x), Array.from(o)]); return o; } };
      let fit = 0, score = 0;
      for (const s of seeds) { const game = new env.Game(s); fit += playEpisode(game, rec, env.maxSteps); score = Math.max(score, game.score); }
      g.fit = fit / seeds.length; g.adj = g.fit - this.energy(net); g.ref = seen;
      if (g.parentFit !== undefined) g.stuck = g.fit > g.parentFit + 1e-9 ? 0 : Math.min(20, g.stuck + 1); // stress
      rows.push({ g, net, score });
      if (onProgress && i % 10 === 9) await onProgress((i + 1) / N);
    }
    // report
    const byFit = rows.slice().sort((a, b) => b.g.adj - a.g.adj), fits = rows.map(r => r.g.fit), mean = fits.reduce((s, f) => s + f, 0) / N;
    const rank = new Map(byFit.map((r, k) => [r.g, k / (N - 1 || 1)]));
    const avg = f => rows.reduce((s, r) => s + f(r), 0) / N;
    const shrunk = this.pop.filter(g => g.safeShrunk).length / N;
    const res = { gen: this.gen, pop: N, best: Math.max(...fits), mean, sd: Math.sqrt(fits.reduce((s, f) => s + (f - mean) ** 2, 0) / N),
      score: Math.max(...rows.map(r => r.score)), species: [], extinct: 0,
      top: byFit.filter((r, k, a) => a.findIndex(x => x.g.fit === r.g.fit && x.net.edges.length === r.net.edges.length) === k).slice(0, 4)
        .map(r => ({ net: r.net.data(), fit: r.g.fit })),
      snap: { hidden: avg(r => r.net.nHid), links: avg(r => r.net.edges.length), cross: avg(r => r.net.cross), sigma: avg(r => r.g.sigma),
        bestHidden: byFit[0].net.nHid, bestLinks: byFit[0].net.edges.length, shrunk } };
    // next generation: each cell keeps its brain if it is the best nearby, otherwise a neighbour's child moves in
    const R = P.radius, nxt = new Array(N);
    for (let i = 0; i < N; i++) {
      let best = i;
      for (let d = -R; d <= R; d++) { const j = (i + d + N) % N; if (this.pop[j].adj > this.pop[best].adj) best = j; }
      if (best === i) { const keep = SNAP.copy(this.pop[i]); keep.ref = this.pop[i].ref; keep.parentFit = this.pop[i].fit; keep.stuck = this.pop[i].stuck; nxt[i] = keep; continue; }
      const p = this.pop[best], explore = (0.5 + 1.5 * rank.get(p)) * (1 + 0.1 * p.stuck);
      const c = this.child(p, explore);
      c.parentFit = p.fit;
      nxt[i] = c;
    }
    for (const g of nxt) delete g.ref; // children record their own situations when they play
    this.pop = nxt; this.gen++;
    return res;
  }

  toJSON() { return { pop: this.pop.map(({ nodes, links, sigma, stuck, parentFit }) => ({ nodes, links, sigma, stuck, parentFit })), gen: this.gen, nextId: this.nextId }; }
  static fromJSON(d, P, env) {
    const t = new SNAP(P, env);
    t.pop = d.pop.map(g => ({ ...g, fit: 0, adj: 0 })); t.gen = d.gen; t.nextId = d.nextId;
    return t;
  }
}
