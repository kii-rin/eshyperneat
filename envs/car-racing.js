// Car Racing: drive laps around a random loop track using 9 distance sensors fanned from far left to far right.
// Built to test SNAP: the sensors mirror left and right (its two halves), and the car cannot take a hairpin at full
// speed (sideways grip is limited), so it must brake before tight turns and go fast on straights.
// Inputs: 9 sensor distances to the track edge, speed, heading relative to the track.
// Outputs: steering (-1 left .. 1 right) and throttle (above 0 accelerate, below 0 brake).
// Reward: 100 per lap, paid continuously for progress along the track; leaving the track ends the run (-10).
const W = 500, H = 360, CELL = 2, HALF = 17, RAYS = 9, RAY_MAX = 150;
const V_MAX = 6, ACC = 0.22, BRAKE = 0.45, DRAG = 0.012, GRIP = 0.32, TURN = 0.11; // per frame, in pixels
const cache = new Map(); // seed -> track (the same seed always builds the same track)

function rng(seed) { // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeTrack(seed) { // a closed loop: wobbly radius around the centre, smoothed, sampled every ~2 px
  const r = rng(seed), K = 12, pts = [];
  for (let i = 0; i < K; i++) {
    const a = (i / K) * 2 * Math.PI, rad = 0.45 + 0.55 * r();
    pts.push([W / 2 + Math.cos(a) * rad * (W / 2 - 40), H / 2 + Math.sin(a) * rad * (H / 2 - 36)]);
  }
  const cr = (p0, p1, p2, p3, t) => { // Catmull-Rom spline
    const t2 = t * t, t3 = t2 * t;
    return [0, 1].map(k => 0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3));
  };
  const raw = [];
  for (let i = 0; i < K; i++) for (let s = 0; s < 40; s++) raw.push(cr(pts[(i - 1 + K) % K], pts[i], pts[(i + 1) % K], pts[(i + 2) % K], s / 40));
  const line = [raw[0]]; // resample evenly
  for (const p of raw) { const q = line.at(-1); if (Math.hypot(p[0] - q[0], p[1] - q[1]) >= 2) line.push(p); }
  const cum = [0];
  for (let i = 1; i < line.length; i++) cum.push(cum[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
  const len = cum.at(-1) + Math.hypot(line[0][0] - line.at(-1)[0], line[0][1] - line.at(-1)[1]);
  const gw = Math.ceil(W / CELL), gh = Math.ceil(H / CELL), grid = new Uint8Array(gw * gh), rc = Math.ceil(HALF / CELL);
  for (const [x, y] of line) { // paint the road into a grid, for fast sensors and off-track checks
    const cx = Math.floor(x / CELL), cy = Math.floor(y / CELL);
    for (let dy = -rc; dy <= rc; dy++) for (let dx = -rc; dx <= rc; dx++) {
      const gx = cx + dx, gy = cy + dy;
      if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
      if (((gx + 0.5) * CELL - x) ** 2 + ((gy + 0.5) * CELL - y) ** 2 <= HALF * HALF) grid[gy * gw + gx] = 1;
    }
  }
  return { line, cum, len, grid, gw, gh };
}

class Game {
  constructor(seed) {
    if (!cache.has(seed)) { if (cache.size > 64) cache.clear(); cache.set(seed, makeTrack(seed)); }
    this.tr = cache.get(seed);
  }
  onRoad(x, y) {
    const gx = Math.floor(x / CELL), gy = Math.floor(y / CELL), T = this.tr;
    return gx >= 0 && gy >= 0 && gx < T.gw && gy < T.gh && T.grid[gy * T.gw + gx] === 1;
  }
  reset() {
    const L = this.tr.line;
    this.x = L[0][0]; this.y = L[0][1]; this.h = Math.atan2(L[3][1] - L[0][1], L[3][0] - L[0][0]);
    this.v = 1; this.idx = 0; this.dist = 0; this.t = 0; this.score = 0; this.over = ''; this.best = 0; this.stall = 0;
    this.steer = 0; this.thr = 0; this.rays = [];
    return this.observe();
  }
  sense() { // distance along each ray until it leaves the road
    this.rays = [];
    for (let k = 0; k < RAYS; k++) {
      const a = this.h + (k / (RAYS - 1) - 0.5) * Math.PI, c = Math.cos(a), s = Math.sin(a);
      let d = 0;
      while (d < RAY_MAX && this.onRoad(this.x + c * d, this.y + s * d)) d += 3;
      this.rays.push(Math.min(d, RAY_MAX));
    }
    return this.rays;
  }
  observe() {
    const L = this.tr.line, n = L.length, p = L[this.idx], q = L[(this.idx + 3) % n];
    const err = Math.atan2(Math.sin(Math.atan2(q[1] - p[1], q[0] - p[0]) - this.h), Math.cos(Math.atan2(q[1] - p[1], q[0] - p[0]) - this.h));
    return [...this.sense().map(d => (d / RAY_MAX) * 2 - 1), this.v / V_MAX * 2 - 1, err];
  }
  step(out) {
    const st = Math.max(-1, Math.min(1, out[0])), th = Math.max(-1, Math.min(1, out[1]));
    this.steer = st; this.thr = th; this.t++;
    this.v += th > 0 ? ACC * th : BRAKE * th;
    this.v = Math.max(0, Math.min(V_MAX, this.v - DRAG * this.v));
    const turn = Math.max(-GRIP / Math.max(this.v, 0.5), Math.min(GRIP / Math.max(this.v, 0.5), st * TURN)); // grip limit
    this.h += turn;
    this.x += Math.cos(this.h) * this.v; this.y += Math.sin(this.h) * this.v;
    // progress: follow the nearest point of the centre line forward
    const L = this.tr.line, n = L.length;
    let bi = this.idx, bd = Infinity;
    for (let k = -6; k <= 14; k++) {
      const j = (this.idx + k + n) % n, d = (L[j][0] - this.x) ** 2 + (L[j][1] - this.y) ** 2;
      if (d < bd) { bd = d; bi = j; }
    }
    let step = this.tr.cum[bi] - this.tr.cum[this.idx];
    if (step < -this.tr.len / 2) step += this.tr.len; else if (step > this.tr.len / 2) step -= this.tr.len;
    this.idx = bi; this.dist += step;
    let reward = (step / this.tr.len) * 100, done = false;
    this.score = Math.max(this.score, Math.floor(this.dist / this.tr.len));
    if (this.dist > this.best + 1) { this.best = this.dist; this.stall = 0; } else if (++this.stall > 90) { done = true; this.over = 'stalled'; }
    if (!this.onRoad(this.x, this.y)) { reward -= 10; done = true; this.over = 'off track'; }
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing
  draw(c, o = {}) { // o.agentOnly: just the car; o.color: 0..5
    if (o.agentOnly) return this.drawCar(c, o.color, false);
    const T = this.tr, L = T.line;
    c.fillStyle = '#0b1a2e'; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 90; i++) { c.fillStyle = 'rgba(95,224,160,.05)'; c.fillRect((i * 97) % W, (i * 61) % H, 3, 3); } // grass speckle
    const path = () => { c.beginPath(); L.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); };
    c.lineJoin = 'round'; c.lineCap = 'round';
    path(); c.strokeStyle = '#e8ecf8'; c.lineWidth = HALF * 2 + 6; c.stroke(); // kerb
    path(); c.strokeStyle = '#ff7aa2'; c.setLineDash([10, 10]); c.stroke(); c.setLineDash([]);
    path(); c.strokeStyle = '#2b3350'; c.lineWidth = HALF * 2; c.stroke(); // asphalt
    path(); c.strokeStyle = 'rgba(232,236,248,.35)'; c.lineWidth = 1.5; c.setLineDash([8, 10]); c.stroke(); c.setLineDash([]);
    const [sx, sy] = L[0], [nx, ny] = L[3], a = Math.atan2(ny - sy, nx - sx) + Math.PI / 2; // start line, checked
    for (let k = -4; k < 4; k++) for (let r = 0; r < 2; r++) {
      c.fillStyle = (k + r) % 2 ? '#e8ecf8' : '#0b1238';
      const px = sx + Math.cos(a) * (k * HALF / 4) + Math.cos(a - Math.PI / 2) * r * 4, py = sy + Math.sin(a) * (k * HALF / 4) + Math.sin(a - Math.PI / 2) * r * 4;
      c.fillRect(px - 2, py - 2, 4.3, 4.3);
    }
    this.drawCar(c, o.color, true);
    c.font = '600 15px "Chakra Petch", sans-serif'; c.fillStyle = '#eaf4ff';
    c.fillText(`lap ${this.score + 1} · ${((Math.max(0, this.dist) / T.len % 1) * 100).toFixed(0)}%`, 12, 22);
    if (this.over) { c.fillStyle = '#ff7aa2'; c.fillText(this.over, 12, 42); }
  }
  drawCar(c, k = 0, rays) {
    const col = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8'][k % 6];
    if (rays && this.rays.length) { // the sensors
      c.lineWidth = 1;
      this.rays.forEach((d, i) => {
        const a = this.h + (i / (RAYS - 1) - 0.5) * Math.PI;
        c.strokeStyle = `rgba(111,195,255,${0.12 + 0.25 * (1 - d / RAY_MAX)})`;
        c.beginPath(); c.moveTo(this.x, this.y); c.lineTo(this.x + Math.cos(a) * d, this.y + Math.sin(a) * d); c.stroke();
      });
    }
    c.save(); c.translate(this.x, this.y); c.rotate(this.h);
    c.fillStyle = 'rgba(255,240,200,.18)'; c.beginPath(); c.moveTo(8, -4); c.lineTo(30, -10); c.lineTo(30, 10); c.lineTo(8, 4); c.closePath(); c.fill(); // headlights
    c.fillStyle = '#0b1238'; c.fillRect(-7, -6.5, 4, 2); c.fillRect(-7, 4.5, 4, 2); c.fillRect(4, -6.5, 4, 2); c.fillRect(4, 4.5, 4, 2); // wheels
    c.fillStyle = col; c.beginPath(); c.roundRect(-9, -5, 18, 10, 3); c.fill();
    c.fillStyle = 'rgba(11,18,56,.85)'; c.fillRect(0, -3.5, 4, 7); // windscreen
    if (this.thr < -0.1) { c.fillStyle = '#ff4d6d'; c.fillRect(-9.5, -4, 1.5, 2.5); c.fillRect(-9.5, 1.5, 1.5, 2.5); } // brake lights
    c.restore();
  }
}

export default {
  name: 'Car Racing',
  inputs: ['far L', 'L', 'mid L', 'near L', 'ahead', 'near R', 'mid R', 'R', 'far R', 'speed', 'heading'],
  outputs: ['steer', 'throttle'],
  scoreName: 'laps',
  width: W, height: H,
  maxSteps: 1500,
  Game,
};
