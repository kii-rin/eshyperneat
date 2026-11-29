// NEAT and ES-HyperNEAT in plain JavaScript (PPO: ppo.js, CMA-ES: cmaes.js, SNAP: snap.js). Runs in the browser; no build step.
//  NEAT:         the genome is the brain itself.
//  ES-HyperNEAT: NEAT evolves a CPPN (a pattern); a quadtree search over it places the neurons and links.
export const C_IN = 6, C_OUT = 6; // CPPN inputs 0..5 = x1 y1 x2 y2 distance bias; node 6 is the output
const N_ACT = 5; // CPPN activations: tanh sin gauss abs linear

// Settings shared by both methods, then each method's own. Mutation rates: wProb = chance a genome's weights
// are touched, elite = share of the best kept unchanged each generation (steadier average), wRate = chance per link, wPower = size of a nudge, wReplace = chance per link of a fresh weight.
export const COMMON = { pop: 100, episodes: 3, newLevelsEvery: 10, stag: 15 };
export const METHODS = {
  neat: { name: 'NEAT', elite: 0.3, wProb: 0.8, wRate: 0.3, wPower: 0.2, wReplace: 0.02, addNode: 0.03, addConn: 0.08, toggle: 0.01, actMut: 0 },
  es: { name: 'ES-HyperNEAT', elite: 0.2, wProb: 0.6, wRate: 0.1, wPower: 0.1, wReplace: 0.005, addNode: 0.02, addConn: 0.03, toggle: 0.005, actMut: 0.02,
    initDepth: 2, maxDepth: 3, varThr: 0.03, bandThr: 0.2, iter: 1, wScale: 3, direct: true, maxHidden: 120 },
  // PPO (ppo.js): hidden = neurons per layer (2 layers), steps = frames played per update, batch = minibatch size,
  // gamma = how far ahead it cares, lambda = advantage smoothing, clip = how far one update may move the policy.
  // SNAP (snap.js): our own method. radius = neighbours on each side that a brain competes with, sigma0 = starting
  // step size, safeDiv = how much a child may act differently from its parent, cost* = energy per neuron / link /
  // link crossing halves / extra path step.
  snap: { name: 'SNAP', pop: 100, episodes: 3, newLevelsEvery: 10, radius: 2, sigma0: 0.5, safeDiv: 0.1,
    addLink: 0.1, addNode: 0.03, delLink: 0.05, mirror: 0.02, costNode: 0.03, costLink: 0.01, costCross: 0.02, costPath: 0.03 },
  // SNAP2 (snap2.js): SNAP evolution and a PPO learner sharing the time. momentum = reuse of the last change that
  // worked, race = share of brains that play every level, share0 = starting time share of the learner (it then adapts),
  // valLevels = unseen levels used to compare the engines and pick the champion, plantShare = share of the weakest
  // brains replaced by the learner's network when it leads. The learner uses PPO's settings.
  snap2: { name: 'SNAP2', pop: 100, episodes: 3, newLevelsEvery: 10, radius: 2, sigma0: 0.5, safeDiv: 0.1,
    addLink: 0.1, addNode: 0.03, delLink: 0.05, mirror: 0.02, costNode: 0.03, costLink: 0.01, costCross: 0.02, costPath: 0.03,
    momentum: 0.5, race: 0.2, share0: 0.6, valLevels: 10, plantShare: 0.25 },
  // CMA-ES (cmaes.js): evolves the weights of a fixed net. pop 0 = the standard size for the net (4 + 3 ln n).
  cma: { name: 'CMA-ES', hidden: 8, pop: 0, sigma0: 0.2, episodes: 3, newLevelsEvery: 10 },
  // ARS (ars.js): dirs = random directions tried per update, top = how many of the best are used, lr = step size,
  // noise = how far each direction is tried, hidden = 0 for the paper's linear brain.
  ars: { name: 'ARS', dirs: 16, top: 8, lr: 0.02, noise: 0.03, hidden: 0 },
  // SAC (sac.js): memory = frames remembered, startSteps = random frames first, steps = frames per report,
  // updateEvery = frames between learning steps (8: learning is the slow part in a browser), tau = how fast the target critics follow, alpha0 = starting randomness.
  sac: { name: 'SAC', hidden: 32, lr: 0.003, batch: 32, gamma: 0.99, tau: 0.005, alpha0: 0.2, memory: 100000, startSteps: 1000, steps: 500, updateEvery: 8 },
  ppo: { name: 'PPO', hidden: 16, lr: 0.001, steps: 2048, epochs: 10, batch: 64, gamma: 0.99, lambda: 0.95, clip: 0.2, entCoef: 0, logStd0: 0 },
};
export const settingsFor = method => ({ ...(method === 'neat' || method === 'es' ? COMMON : {}), ...METHODS[method], method });

const rnd = Math.random, ri = n => Math.floor(rnd() * n);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(6.283185 * rnd());
const byInn = (a, b) => a[4] - b[4];

// --------------------------------------------------------------------- NEAT
// genome = { nodes: [[id, act], ...], conns: [[a, b, w, enabled, innov], ...], fit }
// node ids: inputs 0..nIn-1, outputs nIn..nIn+nOut-1, hidden after that.
// ES-HyperNEAT uses it with the CPPN's 6 inputs and 1 output; NEAT with the game's inputs (+ bias) and outputs.
export class Neat {
  constructor(P, nIn = C_IN, nOut = 1) {
    this.P = P; this.nIn = nIn; this.nOut = nOut; this.cppn = P.method !== 'neat';
    this.innov = new Map(); this.nextInn = 0; this.nextNode = nIn + nOut; this.split = new Map();
    this.species = []; this.nextSp = 1; this.thr = 2; this.gen = 0; this.extinct = 0; this.info = [];
    this.pop = Array.from({ length: P.pop }, () => this.fresh());
  }
  toJSON() { // everything needed to resume; species keep one representative genome
    return { nIn: this.nIn, nOut: this.nOut, innov: [...this.innov], nextInn: this.nextInn, nextNode: this.nextNode, split: [...this.split],
      species: this.species.map(s => ({ id: s.id, rep: s.rep || s.m[0], best: s.best, stale: s.stale, born: s.born })),
      nextSp: this.nextSp, thr: this.thr, gen: this.gen, extinct: this.extinct, pop: this.pop };
  }
  static fromJSON(d, P) {
    const n = Object.create(Neat.prototype);
    Object.assign(n, d, { P, cppn: P.method !== 'neat', innov: new Map(d.innov), split: new Map(d.split), info: [],
      species: d.species.map(s => ({ ...s, best: s.best ?? -Infinity, m: [s.rep] })) });
    return n;
  }
  inn(a, b) {
    const k = a + ':' + b;
    if (!this.innov.has(k)) this.innov.set(k, this.nextInn++);
    return this.innov.get(k);
  }
  fresh() {
    const g = { nodes: [], conns: [], fit: 0 };
    for (let i = 0; i < this.nIn; i++) for (let o = this.nIn; o < this.nIn + this.nOut; o++) g.conns.push([i, o, rnd() * 4 - 2, true, this.inn(i, o)]);
    g.conns.sort(byInn);
    if (this.cppn && rnd() < 0.5) this.addNode(g);
    if (this.cppn && rnd() < 0.3) this.addConn(g);
    return g;
  }
  static clone(g) { return { nodes: g.nodes.map(n => n.slice()), conns: g.conns.map(c => c.slice()), fit: 0 }; }
  addNode(g) {
    const en = g.conns.filter(c => c[3]);
    if (!en.length) return;
    const c = en[ri(en.length)];
    c[3] = false;
    let nid = this.split.get(c[4]);
    if (nid === undefined || g.nodes.some(n => n[0] === nid)) {
      nid = this.nextNode++;
      if (!this.split.has(c[4])) this.split.set(c[4], nid);
    }
    g.nodes.push([nid, this.cppn ? ri(N_ACT) : 0]);
    g.conns.push([c[0], nid, 1, true, this.inn(c[0], nid)], [nid, c[1], c[2], true, this.inn(nid, c[1])]);
    g.conns.sort(byInn);
  }
  static hasPath(g, src, dst) {
    const stack = [src], seen = new Set();
    while (stack.length) {
      const n = stack.pop();
      if (n === dst) return true;
      if (seen.has(n)) continue;
      seen.add(n);
      for (const c of g.conns) if (c[0] === n) stack.push(c[1]);
    }
    return false;
  }
  addConn(g) {
    const hid = g.nodes.map(n => n[0]);
    const outs = Array.from({ length: this.nOut }, (_, o) => this.nIn + o);
    const src = [...Array(this.nIn).keys(), ...hid], tgt = [...hid, ...outs];
    for (let t = 0; t < 20; t++) {
      const a = src[ri(src.length)], b = tgt[ri(tgt.length)];
      if (a === b || g.conns.some(c => c[0] === a && c[1] === b) || Neat.hasPath(g, b, a)) continue;
      g.conns.push([a, b, rnd() * 4 - 2, true, this.inn(a, b)]);
      g.conns.sort(byInn);
      return;
    }
  }
  mutate(g) { // ES-HyperNEAT needs it gentle: a small CPPN change can rebuild the whole brain
    const P = this.P;
    if (rnd() < P.wProb) for (const c of g.conns) {
      const r = rnd();
      if (r < P.wRate) c[2] = Math.max(-5, Math.min(5, c[2] + gauss() * P.wPower));
      else if (r < P.wRate + P.wReplace) c[2] = rnd() * 4 - 2;
    }
    if (rnd() < P.addNode) this.addNode(g);
    if (rnd() < P.addConn) this.addConn(g);
    if (this.cppn && g.nodes.length && rnd() < P.actMut) g.nodes[ri(g.nodes.length)][1] = ri(N_ACT);
    if (rnd() < P.toggle) { const c = g.conns[ri(g.conns.length)]; c[3] = !c[3]; }
  }
  static cross(p1, p2) { // p1 is the fitter parent; its structure is kept
    const m = new Map(p2.conns.map(c => [c[4], c])), na = new Map(p2.nodes.map(n => [n[0], n[1]]));
    const g = { nodes: p1.nodes.map(n => [n[0], na.has(n[0]) && rnd() < 0.5 ? na.get(n[0]) : n[1]]), conns: [], fit: 0 };
    for (const c of p1.conns) {
      const o = m.get(c[4]), s = o && rnd() < 0.5 ? o : c;
      let en = s[3];
      if (o && (!c[3] || !o[3])) en = rnd() >= 0.75;
      g.conns.push([c[0], c[1], s[2], en, c[4]]);
    }
    return g;
  }
  static dist(g1, g2) {
    const a = g1.conns, b = g2.conns;
    let i = 0, j = 0, dis = 0, match = 0, wd = 0;
    while (i < a.length && j < b.length) {
      if (a[i][4] === b[j][4]) { wd += Math.abs(a[i][2] - b[j][2]); match++; i++; j++; }
      else if (a[i][4] < b[j][4]) { dis++; i++; } else { dis++; j++; }
    }
    dis += a.length - i + b.length - j;
    let n = Math.max(a.length, b.length);
    if (n < 20) n = 1;
    return dis / n + 0.5 * (match ? wd / match : 0);
  }
  epoch() {
    const P = this.P, pop = this.pop, old = this.species;
    const target = Math.max(4, Math.min(12, Math.round(P.pop / 12)));
    for (const s of old) s.rep = s.m[ri(s.m.length)];
    for (let tries = 0; ; tries++) { // retune the distance threshold until the species count is near the target
      this.species = old.slice();
      for (const s of old) s.m = [];
      for (const g of pop) {
        let f = this.species.find(s => Neat.dist(g, s.rep) < this.thr);
        if (!f) { f = { id: 0, rep: g, m: [], best: -Infinity, stale: 0, born: this.gen }; this.species.push(f); }
        f.m.push(g);
      }
      const n = this.species.filter(s => s.m.length).length;
      if (tries >= 12 || Math.abs(n - target) <= 2) break;
      this.thr = n < target ? Math.max(0.05, this.thr * 0.85) : this.thr * 1.15;
    }
    for (const s of this.species) if (!s.id) s.id = this.nextSp++;
    this.species = this.species.filter(s => s.m.length);
    const gbest = pop.reduce((a, b) => (b.fit > a.fit ? b : a));
    const minF = Math.min(...pop.map(g => g.fit));
    for (const s of this.species) {
      s.m.sort((a, b) => b.fit - a.fit);
      if (s.m[0].fit > s.best + 1e-9) { s.best = s.m[0].fit; s.stale = 0; } else s.stale++;
    }
    const range = Math.max(...pop.map(g => g.fit)) - minF || 1; // report, like neat-python's species table
    this.info = this.species.map(s => ({ id: s.id, age: this.gen - s.born, size: s.m.length, fit: s.m[0].fit,
      adj: (s.m.reduce((t, g) => t + g.fit, 0) / s.m.length - minF) / range, stag: s.stale, champ: s.m.includes(gbest) }));
    const before = this.species.length;
    if (this.species.length > 3) {
      const keep = this.species.slice().sort((a, b) => b.m[0].fit - a.m[0].fit).slice(0, 3);
      this.species = this.species.filter(s => s.stale < P.stag || keep.includes(s));
    }
    this.extinct += before - this.species.length;
    let tot = 0;
    for (const s of this.species) { s.adj = s.m.reduce((t, g) => t + g.fit - minF, 0) / s.m.length + 1e-6; tot += s.adj; }
    const N = P.pop, floor = this.species.length * 2 < N / 2 ? 2 : 0; // every species keeps a foothold
    const elites = pop.slice().sort((a, b) => b.fit - a.fit).slice(0, Math.max(1, Math.round((P.elite || 0) * N))); // copied unchanged
    const spare = N - elites.length - floor * this.species.length, nxt = elites.map(Neat.clone);
    const breed = s => {
      const k = Math.max(1, Math.ceil(s.m.length * 0.3)), p1 = s.m[ri(k)];
      let ch;
      if (k > 1 && rnd() < 0.75) { const p2 = s.m[ri(k)]; ch = p1.fit >= p2.fit ? Neat.cross(p1, p2) : Neat.cross(p2, p1); }
      else ch = Neat.clone(p1);
      this.mutate(ch);
      return ch;
    };
    for (const s of this.species) {
      let n = floor + Math.floor(s.adj / tot * spare);
      if (n > 0 && s.m.length >= 3 && !elites.includes(s.m[0])) { nxt.push(Neat.clone(s.m[0])); n--; }
      for (; n > 0; n--) nxt.push(breed(s));
    }
    const strong = this.species.slice().sort((a, b) => b.adj - a.adj);
    for (let i = 0; nxt.length < N; i++) nxt.push(breed(strong[i % strong.length]));
    this.pop = nxt.slice(0, N);
    this.gen++;
  }
}

// ------------------------------------------------------------- CPPN evaluation
const ACT = [Math.tanh, Math.sin, s => 2 * Math.exp(-s * s) - 1, s => Math.min(1, Math.abs(s)), s => Math.max(-1, Math.min(1, s))];

/** Genome -> function (x1, y1, x2, y2) => weight in -1..1 */
export function compileCppn(g) {
  const ids = [0, 1, 2, 3, 4, 5, ...g.nodes.map(n => n[0]), C_OUT], n = ids.length;
  const idx = new Map(ids.map((id, i) => [id, i])), act = new Array(n).fill(0);
  g.nodes.forEach((nd, i) => { act[C_IN + i] = nd[1]; });
  const inc = ids.map(() => []), outs = ids.map(() => []), deg = new Array(n).fill(0);
  for (const [a, b, w, en] of g.conns) if (en) {
    const ia = idx.get(a), ib = idx.get(b);
    inc[ib].push([ia, w]); outs[ia].push(ib); deg[ib]++;
  }
  const q = [], steps = [];
  for (let i = 0; i < n; i++) if (!deg[i]) q.push(i);
  while (q.length) {
    const k = q.pop();
    if (k >= C_IN) steps.push({ f: ACT[act[k]], src: inc[k].map(x => x[0]), w: inc[k].map(x => x[1]), k });
    for (const b of outs[k]) if (--deg[b] === 0) q.push(b);
  }
  const v = new Float64Array(n);
  return (x1, y1, x2, y2) => {
    v.fill(0);
    v[0] = x1; v[1] = y1; v[2] = x2; v[3] = y2; v[4] = Math.hypot(x2 - x1, y2 - y1); v[5] = 1;
    for (const s of steps) {
      let sum = 0;
      for (let j = 0; j < s.src.length; j++) sum += s.w[j] * v[s.src[j]];
      v[s.k] = s.f(sum);
    }
    return v[n - 1];
  };
}

// ------------------------------------------- ES-HyperNEAT substrate search
function leaves(p, acc) { if (!p.c) acc.push(p.w); else for (const c of p.c) leaves(c, acc); return acc; }
function variance(p) {
  if (!p.c) return 0;
  const a = leaves(p, []), m = a.reduce((s, x) => s + x, 0) / a.length;
  return a.reduce((s, x) => s + (x - m) * (x - m), 0) / a.length;
}
function prune(p, cands, P) {
  for (const c of p.c) {
    if (c.c && variance(c) >= P.varThr) prune(c, cands, P);
    else cands.push([c.x, c.y, c.w, p.hw]);
  }
}

/** For each source point, find the points it should connect to: [[[x, y, w], ...], ...] */
function explore(cq, srcs, outgoing, P) {
  return srcs.map(([sx, sy]) => {
    const W = outgoing ? (x, y) => cq(sx, sy, x, y) : (x, y) => cq(x, y, sx, sy);
    const root = { x: 0, y: 0, w: 0, hw: 1, l: 0, c: null }, stack = [root];
    while (stack.length) { // divide where the CPPN pattern varies
      const p = stack.pop(), h = p.hw / 2, l = p.l + 1;
      p.c = [[-1, -1], [-1, 1], [1, -1], [1, 1]].map(([dx, dy]) => {
        const x = p.x + dx * h, y = p.y + dy * h;
        return { x, y, w: W(x, y), hw: h, l, c: null };
      });
      if (l < P.initDepth || (l < P.maxDepth && variance(p) > P.varThr)) stack.push(...p.c);
    }
    const cands = [];
    prune(root, cands, P);
    const res = [];
    for (const [x, y, w, d] of cands) { // band pruning: keep points that stand out from their neighbours
      const dl = Math.abs(w - W(x - d, y)), dr = Math.abs(w - W(x + d, y));
      const dt = Math.abs(w - W(x, y - d)), db = Math.abs(w - W(x, y + d));
      if (Math.max(Math.min(dl, dr), Math.min(dt, db)) > P.bandThr) res.push([x, y, w]);
    }
    return res;
  });
}

/** CPPN -> brain. Inputs (plus a bias) sit on y = -1, outputs on y = 1, hidden neurons are discovered between. */
export function buildNet(cq, nIn, nOut, P) {
  const ni = nIn + 1;
  const inPos = Array.from({ length: ni }, (_, i) => [ni === 1 ? 0 : -1 + 2 * i / (ni - 1), -1]);
  const outPos = Array.from({ length: nOut }, (_, o) => [nOut === 1 ? 0 : -1 + 2 * o / (nOut - 1), 1]);
  const hid = new Map(), conns = []; // hid: "x,y" -> [x, y]; conns: [srcKey, dstKey, w]
  const grow = (keys, positions) => {
    const fresh = [];
    explore(cq, positions, true, P).forEach((res, i) => {
      for (const [x, y, w] of res) {
        const k = x + ',' + y;
        if (!hid.has(k)) {
          if (hid.size >= P.maxHidden) continue;
          hid.set(k, [x, y]); fresh.push(k);
        }
        conns.push([keys[i], k, w]);
      }
    });
    return fresh;
  };
  let frontier = grow(inPos.map((_, i) => 'i' + i), inPos);
  for (let it = 0; it < P.iter; it++) frontier = grow(frontier, frontier.map(k => hid.get(k)));
  explore(cq, outPos, false, P).forEach((res, o) => {
    for (const [x, y, w] of res) if (hid.has(x + ',' + y)) conns.push([x + ',' + y, 'o' + o, w]);
  });
  if (P.direct) for (let i = 0; i < ni; i++) for (let o = 0; o < nOut; o++) {
    const w = cq(inPos[i][0], inPos[i][1], outPos[o][0], outPos[o][1]);
    if (Math.abs(w) > 0.2) conns.push(['i' + i, 'o' + o, w]);
  }
  // keep only hidden neurons that sit on a path from an input to an output
  const fw = new Map(), bw = new Map();
  for (const [s, t] of conns) {
    if (!fw.has(s)) fw.set(s, []); fw.get(s).push(t);
    if (!bw.has(t)) bw.set(t, []); bw.get(t).push(s);
  }
  const reach = (starts, adj) => {
    const seen = new Set(starts), stack = starts.slice();
    while (stack.length) for (const m of adj.get(stack.pop()) || []) if (!seen.has(m)) { seen.add(m); stack.push(m); }
    return seen;
  };
  const fromIn = reach(inPos.map((_, i) => 'i' + i), fw), toOut = reach(outPos.map((_, o) => 'o' + o), bw);
  const kept = [...hid.keys()].filter(k => fromIn.has(k) && toOut.has(k))
    .sort((a, b) => hid.get(a)[1] - hid.get(b)[1] || hid.get(a)[0] - hid.get(b)[0]);
  const index = new Map(), pos = [];
  inPos.forEach((p, i) => { index.set('i' + i, pos.length); pos.push(p); });
  kept.forEach(k => { index.set(k, pos.length); pos.push(hid.get(k)); });
  outPos.forEach((p, o) => { index.set('o' + o, pos.length); pos.push(p); });
  const edges = [];
  for (const [s, t, w] of conns) if (index.has(s) && index.has(t)) edges.push([index.get(s), index.get(t), w * P.wScale]);
  const groups = []; // hidden neurons with the same depth update together, then the outputs
  let a = ni;
  for (let j = 1; j <= kept.length; j++)
    if (j === kept.length || hid.get(kept[j])[1] !== hid.get(kept[j - 1])[1]) { groups.push([a, ni + j]); a = ni + j; }
  groups.push([ni + kept.length, pos.length]);
  return new Net({ n: pos.length, nIn, nOut, edges, groups, pos, nHid: kept.length });
}

// ------------------------------------------------------------- NEAT brains
/** NEAT genome -> brain. Hidden neurons are laid out by depth (longest path from an input), for running and drawing. */
export function neatNet(g, nIn, nOut) {
  const ni = nIn + 1, hidIds = new Set(g.nodes.map(n => n[0])), en = g.conns.filter(c => c[3]);
  const depth = new Map([...Array(ni).keys()].map(i => [i, 0]));
  for (let it = 0; it <= hidIds.size; it++) {
    let changed = false;
    for (const [a, b] of en) if (depth.has(a) && hidIds.has(b) && !(depth.get(b) >= depth.get(a) + 1)) { depth.set(b, depth.get(a) + 1); changed = true; }
    if (!changed) break;
  }
  const hid = [...hidIds].filter(id => depth.has(id)).sort((a, b) => depth.get(a) - depth.get(b) || a - b);
  const maxD = Math.max(1, ...hid.map(id => depth.get(id))), index = new Map(), pos = [];
  const spread = (k, K, m) => (K === 1 ? 0 : -m + 2 * m * k / (K - 1));
  for (let i = 0; i < ni; i++) { index.set(i, pos.length); pos.push([spread(i, ni, 1), -1]); }
  const layer = new Map();
  for (const id of hid) { const d = depth.get(id); if (!layer.has(d)) layer.set(d, []); layer.get(d).push(id); }
  for (const id of hid) { const L = layer.get(depth.get(id)); const k = L.indexOf(id);
    index.set(id, pos.length); pos.push([spread(k, L.length, 0.8), -0.8 + 1.6 * depth.get(id) / (maxD + 1)]); }
  for (let o = 0; o < nOut; o++) { index.set(ni + o, pos.length); pos.push([spread(o, nOut, 1), 1]); }
  const edges = en.filter(([a, b]) => index.has(a) && index.has(b)).map(([a, b, w]) => [index.get(a), index.get(b), w]);
  const groups = [];
  let a = ni;
  for (let j = 1; j <= hid.length; j++)
    if (j === hid.length || depth.get(hid[j]) !== depth.get(hid[j - 1])) { groups.push([a, ni + j]); a = ni + j; }
  groups.push([ni + hid.length, pos.length]);
  return new Net({ n: pos.length, nIn, nOut, edges, groups, pos, nHid: hid.length });
}

/** A fixed, fully connected net (PPO, CMA-ES) as a drawable brain. Weights are packed per layer:
 *  [w(out 0, in 0..), w(out 1, in 0..), ..., biases]. linearOut: outputs are clipped instead of tanh. */
export function mlpNet(sizes, p, linearOut = false) {
  const nI = sizes[0], ni = nI + 1, L = sizes.length - 1, pos = [], edges = [], groups = [];
  const spread = (k, K, m) => (K === 1 ? 0 : -m + 2 * m * k / (K - 1));
  for (let i = 0; i < ni; i++) pos.push([spread(i, ni, 1), -1]);
  let off = 0, from = 0;
  for (let l = 0; l < L; l++) {
    const sI = sizes[l], sO = sizes[l + 1], to = pos.length;
    for (let o = 0; o < sO; o++) pos.push([spread(o, sO, l === L - 1 ? 1 : 0.85), l === L - 1 ? 1 : -0.35 + 0.7 * l / Math.max(1, L - 2)]);
    for (let o = 0; o < sO; o++) {
      for (let i = 0; i < sI; i++) edges.push([from + i, to + o, p[off + o * sI + i]]);
      edges.push([nI, to + o, p[off + sO * sI + o]]); // bias neuron
    }
    groups.push([to, to + sO]);
    off += sO * (sI + 1); from = to;
  }
  return new Net({ n: pos.length, nIn: nI, nOut: sizes[L], edges, groups, pos, nHid: pos.length - ni - sizes[L], linearOut });
}
export const mlpSize = sizes => sizes.slice(1).reduce((t, s, l) => t + s * (sizes[l] + 1), 0);

/** Genome -> brain, by method. */
export function makeNet(g, nIn, nOut, P) {
  return P.method === 'neat' ? neatNet(g, nIn, nOut) : buildNet(compileCppn(g), nIn, nOut, P);
}

// ---------------------------------------------------------------- the brain
/** Neurons update in depth groups; links that point backwards read the previous step's value (memory). */
export class Net {
  constructor(d) {
    Object.assign(this, d);
    this.inc = Array.from({ length: d.n }, () => []);
    for (const [a, b, w] of d.edges) this.inc[b].push(a, w);
    this.val = new Float64Array(d.n);
    this.tmp = new Float64Array(d.n);
  }
  data() { return { n: this.n, nIn: this.nIn, nOut: this.nOut, edges: this.edges, groups: this.groups, pos: this.pos, nHid: this.nHid, linearOut: this.linearOut, halves: this.halves }; }
  reset() { this.val.fill(0); }
  step(x) {
    const v = this.val, t = this.tmp;
    for (let i = 0; i < this.nIn; i++) v[i] = x[i];
    v[this.nIn] = 1; // bias neuron
    for (const [a, b] of this.groups) {
      for (let k = a; k < b; k++) {
        const L = this.inc[k];
        let s = 0;
        for (let j = 0; j < L.length; j += 2) s += v[L[j]] * L[j + 1];
        t[k] = this.linearOut && k >= this.n - this.nOut ? Math.max(-1, Math.min(1, s)) : Math.tanh(s); // PPO's outputs are linear
      }
      for (let k = a; k < b; k++) v[k] = t[k];
    }
    return v.subarray(this.n - this.nOut);
  }
}
