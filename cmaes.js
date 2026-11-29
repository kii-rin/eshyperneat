// CMA-ES (Covariance Matrix Adaptation Evolution Strategy) evolving the weights of a fixed network.
// Each generation samples weight vectors around a mean, then moves the mean toward the best ones and learns
// the shape of the search (which weights to change together) in the covariance matrix C. Hansen's standard settings.
import { mlpNet, mlpSize } from './eshyperneat.js';

const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.283185 * Math.random());

/** Eigen-decomposition of a symmetric matrix (cyclic Jacobi). Returns { B (columns = eigenvectors), d (eigenvalues) }. */
function eigen(C, n) {
  const A = C.map(r => Float64Array.from(r)), B = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-30) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < n; k++) { const bkp = B[k][p], bkq = B[k][q]; B[k][p] = c * bkp - s * bkq; B[k][q] = s * bkp + c * bkq; }
    }
  }
  return { B, d: Float64Array.from({ length: n }, (_, i) => Math.max(A[i][i], 1e-20)) };
}

export class CMAES {
  constructor(P, env) {
    this.P = P; this.env = env;
    this.sizes = [env.inputs.length, P.hidden, P.hidden, env.outputs.length];
    const n = this.n = mlpSize(this.sizes), lam = this.lam = P.pop > 0 ? Math.round(P.pop) : 4 + Math.floor(3 * Math.log(n));
    const mu = this.mu = Math.floor(lam / 2);
    let w = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
    const ws = w.reduce((a, b) => a + b, 0);
    this.w = w = w.map(x => x / ws);
    const me = this.mueff = 1 / w.reduce((a, b) => a + b * b, 0);
    this.cc = (4 + me / n) / (n + 4 + 2 * me / n); this.cs = (me + 2) / (n + me + 5);
    this.c1 = 2 / ((n + 1.3) ** 2 + me); this.cmu = Math.min(1 - this.c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me));
    // big brains (e.g. pixel inputs): a full n x n covariance is too slow and too big, so learn only its diagonal
    // (sep-CMA-ES, Ros & Hansen 2008), which can then learn (n + 2) / 3 times faster
    this.sep = n > 400;
    if (this.sep) { const f = (n + 2) / 3; this.c1 *= f; this.cmu = Math.min(1 - this.c1, this.cmu * f); }
    this.damps = 1 + 2 * Math.max(0, Math.sqrt((me - 1) / (n + 1)) - 1) + this.cs;
    this.chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));
    this.m = new Float64Array(n); this.sigma = P.sigma0;
    this.pc = new Float64Array(n); this.ps = new Float64Array(n);
    if (this.sep) { this.c = new Float64Array(n).fill(1); this.D = new Float64Array(n).fill(1); } // c: the diagonal; D = sqrt(c)
    else {
      this.C = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
      this.B = this.C.map(r => Float64Array.from(r)); this.D = new Float64Array(n).fill(1);
    }
    this.gen = 0; this.fevals = 0; this.eigenGen = 0;
  }
  net(x) { return mlpNet(this.sizes, x); }

  /** One generation: sample, score on the same levels, update. Returns the page's report. */
  async next(onProgress, playEpisode) {
    const P = this.P, n = this.n, env = this.env, base = Math.floor(this.gen / P.newLevelsEvery);
    const seeds = Array.from({ length: P.episodes }, (_, k) => base * 1000 + k + 1), rows = [];
    for (let k = 0; k < this.lam; k++) {
      const z = Float64Array.from({ length: n }, gauss), y = new Float64Array(n), x = new Float64Array(n);
      if (this.sep) for (let i = 0; i < n; i++) { y[i] = this.D[i] * z[i]; x[i] = this.m[i] + this.sigma * y[i]; }
      else for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += this.B[i][j] * this.D[j] * z[j]; y[i] = s; x[i] = this.m[i] + this.sigma * s; }
      const net = this.net(x);
      let fit = 0, score = 0;
      for (const s of seeds) { const g = new env.Game(s); fit += playEpisode(g, net, env.maxSteps); score = Math.max(score, g.score); }
      rows.push({ x, y, fit: fit / seeds.length, score, net });
      if (onProgress && k % 4 === 3) await onProgress((k + 1) / this.lam);
    }
    this.fevals += this.lam;
    rows.sort((a, b) => b.fit - a.fit);
    // move the mean toward the best half
    const yw = new Float64Array(n);
    for (let k = 0; k < this.mu; k++) for (let i = 0; i < n; i++) yw[i] += this.w[k] * rows[k].y[i];
    for (let i = 0; i < n; i++) this.m[i] += this.sigma * yw[i];
    // evolution paths
    const { cs, cc, c1, cmu, mueff } = this, invSq = new Float64Array(n), t = new Float64Array(n); // C^-1/2 * yw = B D^-1 B' yw
    if (this.sep) for (let i = 0; i < n; i++) invSq[i] = yw[i] / this.D[i];
    else {
      for (let j = 0; j < n; j++) { let s = 0; for (let i = 0; i < n; i++) s += this.B[i][j] * yw[i]; t[j] = s / this.D[j]; }
      for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += this.B[i][j] * t[j]; invSq[i] = s; }
    }
    const a = Math.sqrt(cs * (2 - cs) * mueff);
    let psn = 0;
    for (let i = 0; i < n; i++) { this.ps[i] = (1 - cs) * this.ps[i] + a * invSq[i]; psn += this.ps[i] ** 2; }
    psn = Math.sqrt(psn);
    const hsig = psn / Math.sqrt(1 - (1 - cs) ** (2 * (this.gen + 1))) / this.chiN < 1.4 + 2 / (n + 1) ? 1 : 0;
    const b = hsig * Math.sqrt(cc * (2 - cc) * mueff);
    for (let i = 0; i < n; i++) this.pc[i] = (1 - cc) * this.pc[i] + b * yw[i];
    // covariance: rank-one (pc) + rank-mu (best steps)
    const keep = 1 - c1 - cmu + (1 - hsig) * c1 * cc * (2 - cc);
    if (this.sep) for (let i = 0; i < n; i++) {
      let r = 0;
      for (let k = 0; k < this.mu; k++) r += this.w[k] * rows[k].y[i] ** 2;
      this.c[i] = keep * this.c[i] + c1 * this.pc[i] ** 2 + cmu * r; this.D[i] = Math.sqrt(this.c[i]);
    }
    else for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let r = 0;
      for (let k = 0; k < this.mu; k++) r += this.w[k] * rows[k].y[i] * rows[k].y[j];
      const v = keep * this.C[i][j] + c1 * this.pc[i] * this.pc[j] + cmu * r;
      this.C[i][j] = v; this.C[j][i] = v;
    }
    this.sigma *= Math.exp(Math.min(1, (cs / this.damps) * (psn / this.chiN - 1)));
    this.gen++;
    if (!this.sep && this.gen - this.eigenGen > this.lam / (c1 + cmu) / n / 10) { // refresh B and D now and then (it is the slow part)
      const e = eigen(this.C, n);
      this.B = e.B; this.D = e.d.map(Math.sqrt); this.eigenGen = this.gen;
    }
    const fits = rows.map(r => r.fit), mean = fits.reduce((s, f) => s + f, 0) / fits.length;
    const dmax = Math.max(...this.D), dmin = Math.min(...this.D);
    let sdMin = Infinity, sdMax = 0;
    for (let i = 0; i < n; i++) { const sd = this.sigma * Math.sqrt(this.sep ? this.c[i] : this.C[i][i]); sdMin = Math.min(sdMin, sd); sdMax = Math.max(sdMax, sd); }
    return { gen: this.gen - 1, pop: this.lam, best: fits[0], mean, sd: Math.sqrt(fits.reduce((s, f) => s + (f - mean) ** 2, 0) / fits.length),
      score: Math.max(...rows.map(r => r.score)), species: [], extinct: 0,
      top: rows.slice(0, 4).map(r => ({ net: r.net.data(), fit: r.fit })),
      cma: { fevals: this.fevals, axisRatio: dmax / dmin, sigma: this.sigma, minStd: sdMin, maxStd: sdMax, n } };
  }

  toJSON() {
    const a = x => Array.from(x);
    return { m: a(this.m), sigma: this.sigma, pc: a(this.pc), ps: a(this.ps), ...(this.sep ? { c: a(this.c) } : { C: this.C.map(a) }), gen: this.gen, fevals: this.fevals };
  }
  static fromJSON(d, P, env) {
    const t = new CMAES(P, env);
    t.m.set(d.m); t.pc.set(d.pc); t.ps.set(d.ps);
    Object.assign(t, { sigma: d.sigma, gen: d.gen, fevals: d.fevals });
    if (t.sep) { t.c.set(d.c); t.D = t.c.map(Math.sqrt); }
    else { d.C.forEach((r, i) => t.C[i].set(r)); const e = eigen(t.C, t.n); t.B = e.B; t.D = e.d.map(Math.sqrt); t.eigenGen = t.gen; }
    return t;
  }
}
