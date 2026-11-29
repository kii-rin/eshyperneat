// Bird: a pigeon-sized bird in 3D (0.35 kg, 75 cm wingspan, 0.08 m² of wing) that must fly from food to food.
// Physics: a rigid body (position, velocity, orientation, spin) with gravity, body drag and wind. Each wing is three
// pieces and the tail is one; every piece gets lift and drag from the air flowing over it (a wing's lift that stalls past ~17 degrees,
// then flat-plate behaviour), using the air speed it really feels: the bird's speed, its spin, the wing's own flapping
// motion, and the wind. Nothing is scripted: flapping, gliding, turning (by rolling) all come from the brain.
// Outputs (7): left/right wing flap (down..up), left/right twist (leading edge down..up), left/right sweep
// (back..forward), tail pitch. Joints follow their targets at muscle-like speed limits.
// Inputs (23): velocity, spin, which way is up (all felt in the bird's own frame), height, direction and distance to
// the food, the 7 joint angles, and a 6 Hz rhythm (sin, cos) like the beat a spinal pattern generator gives.
// Reward: +0.05 per frame in the air, +1 per metre closer to the food, +20 per food, small cost for wing muscle work;
// hitting the ground ends the run with -10.
const W = 520, H = 360, CTRL = 1 / 30, SUB = 4, DT = CTRL / SUB, RHO = 1.2, G = 9.81;
const MASS = 0.35, I = [0.004, 0.006, 0.008], SPAN = 0.33, CHORDS = [0.14, 0.12, 0.09], TAIL_A = 0.012, BODY_CDA = 0.002;
const LIM = { stroke: [-0.9, 1.1, 60], twist: [-0.6, 0.6, 40], sweep: [-0.5, 0.5, 10], tail: [-0.5, 0.5, 10] }; // min, max, rad/s
const N_FOOD = 12, REACH = 1.5;
const COLS = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8', '#ffe066', '#3fd8d0'];

function rng(seed) { // mulberry32: same seed, same food and wind
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// small vector helpers (arrays of 3)
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = a => Math.hypot(a[0], a[1], a[2]), norm = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
// rotation matrix (body -> world) from a quaternion [w, x, y, z]
function rot(q) {
  const [w, x, y, z] = q;
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
const toWorld = (R, v) => [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2], R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]];
const toBody = (R, v) => [R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2], R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2], R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2]];

// The lifting surfaces in the bird's frame (x forward, y left, z up) for the given joint angles.
// Each: centre r, span axis s, chord axis c (towards the leading edge), normal n (top side), area A.
function surfaces(j) {
  const out = [];
  for (const side of [1, -1]) { // 1 = left wing, -1 = right wing
    const k = side > 0 ? 0 : 1, f = j[k], tw = j[2 + k], sw = j[4 + k];
    const s = [Math.sin(sw) * Math.cos(f), side * Math.cos(f) * Math.cos(sw), Math.sin(f)];
    const c0 = norm(sub([1, 0, 0], mul(s, s[0]))), n0 = mul(norm(cross(c0, s)), side);
    const c = add(mul(c0, Math.cos(tw)), mul(n0, Math.sin(tw))), n = sub(mul(n0, Math.cos(tw)), mul(c0, Math.sin(tw)));
    const root = [-0.01, side * 0.04, 0.02];
    for (let i = 0; i < 3; i++) out.push({ r: add(root, mul(s, SPAN * (i + 0.5) / 3)), s, c, n, A: CHORDS[i] * SPAN / 3, chord: CHORDS[i], side, i });
  }
  const d = j[6]; // tail: pitch only
  out.push({ r: [-0.17, 0, 0], s: [0, 1, 0], c: [Math.cos(d), 0, Math.sin(d)], n: [-Math.sin(d), 0, Math.cos(d)], A: TAIL_A, chord: 0.1, side: 0, i: 3 });
  return out;
}

let camYaw = null; // chase camera heading, shared with the extra birds drawn on top

class Game {
  constructor(seed) {
    const r = rng(seed);
    this.food = []; let p = [0, 0, 10], heading = 0;
    for (let i = 0; i < N_FOOD; i++) {
      if (i) heading += (r() * 2 - 1) * 1.1; // turns up to about 60 degrees
      const d = i ? 14 + r() * 10 : 10 + r() * 4; // the first one is an easy glide away
      p = [p[0] + d * Math.cos(heading), p[1] + d * Math.sin(heading), i ? Math.max(3, Math.min(22, p[2] + (r() * 2 - 1) * 6)) : 8.5 + r()];
      this.food.push(p);
    }
    this.wind0 = [(r() * 2 - 1) * 2.5, (r() * 2 - 1) * 2.5, 0];
    this.gusts = Array.from({ length: 3 }, () => ({ k: [r() * 0.2, r() * 0.2, r() * 0.1], f: 0.3 + r(), p: r() * 6.28, a: [(r() * 2 - 1) * 2, (r() * 2 - 1) * 2, (r() * 2 - 1) * 1] }));
  }
  wind(p, t) {
    let w = this.wind0;
    for (const g of this.gusts) w = add(w, mul(g.a, Math.sin(dot(g.k, p) + g.f * t + g.p)));
    return w;
  }
  reset() {
    this.p = [0, 0, 10]; this.v = [11, 0, 0]; this.q = [1, 0, 0, 0]; this.w = [0, 0, 0];
    this.j = [0.1, 0.1, 0.05, 0.05, 0, 0, 0]; this.jr = new Array(7).fill(0); // joint angles and their speeds
    this.t = 0; this.next = 0; this.score = 0; this.total = 0; this.over = ''; this.dist = len(sub(this.food[0], this.p)); this.trail = [];
    this.prevR = surfaces(this.j).map(s => s.r);
    return this.observe();
  }
  observe() {
    const R = rot(this.q), vb = toBody(R, this.v), up = toBody(R, [0, 0, 1]), f = this.food[Math.min(this.next, N_FOOD - 1)];
    const to = sub(f, this.p), d = len(to), tb = toBody(R, mul(to, 1 / (d || 1))), ph = 2 * Math.PI * 6 * this.t * CTRL;
    return [vb[0] / 10, vb[1] / 10, vb[2] / 10, this.w[0] / 10, this.w[1] / 10, this.w[2] / 10, ...up,
      Math.min(1, this.p[2] / 20), ...tb, Math.min(1, d / 30), ...this.j, Math.sin(ph), Math.cos(ph)];
  }
  step(out) {
    const keys = ['stroke', 'stroke', 'twist', 'twist', 'sweep', 'sweep', 'tail'];
    const target = keys.map((k, i) => { const [lo, hi] = LIM[k], o = Math.max(-1, Math.min(1, out[i] || 0)); return lo + (o + 1) / 2 * (hi - lo); });
    let work = 0;
    for (let s = 0; s < SUB; s++) {
      // muscles: joints move towards their targets, no faster than their limits
      for (let i = 0; i < 7; i++) {
        const max = LIM[keys[i]][2], rate = Math.max(-max, Math.min(max, (target[i] - this.j[i]) * 40));
        this.j[i] += rate * DT; this.jr[i] = rate; if (i < 2) work += Math.abs(rate) * DT;
      }
      const R = rot(this.q), vb = toBody(R, this.v), wind = toBody(R, this.wind(this.p, this.t * CTRL + s * DT));
      const surf = surfaces(this.j);
      let F = [0, 0, 0], T = [0, 0, 0];
      surf.forEach((S, k) => {
        const own = mul(sub(S.r, this.prevR[k]), 1 / DT); // the wing's own flapping motion
        this.prevR[k] = S.r;
        const vel = add(add(vb, cross(this.w, S.r)), own);
        let air = sub(wind, vel); // air flowing over the piece
        air = sub(air, mul(S.s, dot(air, S.s))); // the span-wise part makes no lift
        const sp = len(air); if (sp < 1e-6) return;
        const a = Math.atan2(dot(air, S.n), -dot(air, S.c)); // angle of attack: air from below is positive
        const ae = a + (S.side ? 0.07 : 0); // wings are cambered: they still lift a little at zero angle
        const qA = 0.5 * RHO * sp * sp * S.A, cl = 1.2 * Math.sin(2 * ae) + 3.3 * Math.sin(ae) * Math.exp(-((ae / 0.3) ** 2)), cd = 0.04 + 1.6 * Math.sin(a) ** 2;
        const u = mul(air, 1 / sp), ln = norm(sub(S.n, mul(u, dot(S.n, u)))); // lift: across the flow, towards the top side
        const f = add(mul(ln, qA * cl), mul(u, qA * cd));
        F = add(F, f); T = add(T, cross(S.r, f));
      });
      const ab = sub(wind, vb); F = add(F, mul(ab, 0.5 * RHO * BODY_CDA * len(ab)));
      // motion
      const acc = add(mul(toWorld(R, F), 1 / MASS), [0, 0, -G]);
      this.v = add(this.v, mul(acc, DT)); this.p = add(this.p, mul(this.v, DT));
      const Iw = [I[0] * this.w[0], I[1] * this.w[1], I[2] * this.w[2]], gy = cross(this.w, Iw);
      this.w = this.w.map((x, i) => Math.max(-40, Math.min(40, x + (T[i] - gy[i]) / I[i] * DT)));
      const [qw, qx, qy, qz] = this.q, [wx, wy, wz] = this.w, h = 0.5 * DT;
      const nq = [qw - h * (qx * wx + qy * wy + qz * wz), qx + h * (qw * wx + qy * wz - qz * wy), qy + h * (qw * wy + qz * wx - qx * wz), qz + h * (qw * wz + qx * wy - qy * wx)];
      const l = Math.hypot(...nq); this.q = nq.map(x => x / l);
      if (this.p[2] < 0.05) break;
    }
    this.t++;
    let reward = 0.05 - 0.02 * work, done = false;
    const f = this.food[this.next], d = len(sub(f, this.p));
    reward += Math.max(-1, Math.min(1, this.dist - d)); this.dist = d;
    if (d < REACH) {
      reward += 20; this.score++; this.next++;
      if (this.next >= N_FOOD) { done = true; this.over = 'ate everything!'; }
      else this.dist = len(sub(this.food[this.next], this.p));
    }
    if (this.p[2] < 0.05) { this.over = 'hit the ground'; reward = -10; done = true; }
    else if (this.p[2] > 80) { this.over = 'flew off'; reward = -10; done = true; }
    this.total += reward;
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing (simple 3D: chase camera, flat shading)
  camera() {
    const hv = [this.v[0], this.v[1]], yaw = Math.hypot(...hv) > 1 ? Math.atan2(hv[1], hv[0]) : (camYaw ?? 0);
    if (camYaw === null || this.t <= 1) camYaw = yaw;
    let dy = yaw - camYaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); camYaw += dy * 0.08;
    const back = [Math.cos(camYaw), Math.sin(camYaw), 0], eye = add(sub(this.p, mul(back, 4.5)), [0, 0, 1.4]);
    const fwd = norm(sub(add(this.p, mul(back, 2)), eye)), right = norm(cross(fwd, [0, 0, 1])), up = cross(right, fwd);
    return { eye, fwd, right, up };
  }
  proj(cam, p) {
    const d = sub(p, cam.eye), z = dot(d, cam.fwd);
    if (z < 0.2) return null;
    const f = 300 / z; return [W / 2 + dot(d, cam.right) * f, H / 2 - dot(d, cam.up) * f, z];
  }
  drawBird(c, cam, col, alpha = 1) {
    const R = rot(this.q), world = v => add(this.p, toWorld(R, v)), sun = norm([0.4, 0.3, 1]);
    // shadow
    const sh = this.proj(cam, [this.p[0], this.p[1], 0]);
    if (sh) { c.fillStyle = `rgba(0,0,0,${0.25 * alpha})`; c.beginPath(); c.ellipse(sh[0], sh[1], 90 / sh[2], 30 / sh[2], 0, 0, 6.283); c.fill(); }
    const polys = [];
    for (const S of surfaces(this.j)) { // each piece as a quad
      const hs = S.side ? SPAN / 6 : 0.08, hc = S.chord / 2;
      const pts = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => world(add(add(S.r, mul(S.s, a * hs)), mul(S.c, b * hc))));
      const pr = pts.map(p => this.proj(cam, p)); if (pr.some(p => !p)) continue;
      const light = 0.45 + 0.55 * Math.abs(dot(norm(toWorld(R, S.n)), sun));
      polys.push({ pr, z: pr.reduce((s, p) => s + p[2], 0) / 4, light, tail: !S.side });
    }
    const body = [[0.12, 0, 0.02], [-0.16, 0, 0]].map(v => this.proj(cam, world(v)));
    if (body[0] && body[1]) polys.push({ body, z: (body[0][2] + body[1][2]) / 2 });
    polys.sort((a, b) => b.z - a.z);
    c.globalAlpha = alpha;
    for (const P of polys) {
      if (P.body) { c.strokeStyle = '#c9d2e8'; c.lineWidth = Math.max(3, 34 / P.z); c.lineCap = 'round'; c.beginPath(); c.moveTo(P.body[0][0], P.body[0][1]); c.lineTo(P.body[1][0], P.body[1][1]); c.stroke();
        c.fillStyle = col; c.beginPath(); c.arc(P.body[0][0], P.body[0][1], Math.max(2, 14 / P.z), 0, 6.283); c.fill(); continue; }
      const g = Math.round(150 * P.light + 60); c.fillStyle = P.tail ? `rgb(${g - 30},${g - 20},${g})` : `rgb(${g},${g + 10},${g + 25})`;
      c.beginPath(); P.pr.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); c.fill();
    }
    c.globalAlpha = 1;
  }
  draw(c, o = {}) { // o.agentOnly: just the bird (extra birds on one screen); o.color: 0..7
    const cam = this.cam && o.agentOnly ? this.cam : this.camera();
    if (o.agentOnly) { if (!this.over && Game.lastCam) this.drawBird(c, Game.lastCam, COLS[(o.color ?? 0) % COLS.length], 0.7); return; }
    Game.lastCam = cam;
    const sky = c.createLinearGradient(0, 0, 0, H); sky.addColorStop(0, '#6aa7e0'); sky.addColorStop(1, '#cfe6f7');
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    // ground: far away it is one colour up to the horizon, near the bird a grid of fields
    const fh = norm([cam.fwd[0], cam.fwd[1], 0]), hz = this.proj(cam, [cam.eye[0] + fh[0] * 3000, cam.eye[1] + fh[1] * 3000, 0]);
    if (hz) { const ly = this.proj(cam, add([cam.eye[0] + fh[0] * 3000, cam.eye[1] + fh[1] * 3000, 0], mul(cam.right, 3000)));
      const slope = ly ? (ly[1] - hz[1]) / ((ly[0] - hz[0]) || 1e-6) : 0;
      c.fillStyle = '#b5d3a8'; c.beginPath(); c.moveTo(0, hz[1] - slope * hz[0]); c.lineTo(W, hz[1] + slope * (W - hz[0])); c.lineTo(W, H + 400); c.lineTo(0, H + 400); c.closePath(); c.fill(); }
    const gx = Math.round(this.p[0] / 5) * 5, gy = Math.round(this.p[1] / 5) * 5;
    for (let i = -10; i < 10; i++) for (let k = -10; k < 10; k++) {
      const corners = [[0, 0], [5, 0], [5, 5], [0, 5]].map(([a, b]) => this.proj(cam, [gx + i * 5 + a, gy + k * 5 + b, 0]));
      if (corners.some(p => !p)) continue;
      const z = corners[0][2], fade = Math.max(0, Math.min(1, z / 60));
      c.fillStyle = (i + k) & 1 ? `rgb(${88 + 90 * fade},${140 + 70 * fade},${80 + 140 * fade})` : `rgb(${100 + 80 * fade},${152 + 60 * fade},${86 + 135 * fade})`;
      c.beginPath(); corners.forEach(([x, y], n) => (n ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); c.fill();
    }
    // food: glowing seeds on poles, the next one brighter
    this.food.forEach((f, i) => {
      if (i < this.next) return;
      const p = this.proj(cam, f), b = this.proj(cam, [f[0], f[1], 0]); if (!p) return;
      if (b) { c.strokeStyle = 'rgba(60,60,80,.35)'; c.lineWidth = 1; c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(b[0], b[1]); c.stroke(); }
      const r = Math.min(26, Math.max(2, 220 / p[2] * (i === this.next ? 1 : 0.6)));
      c.fillStyle = i === this.next ? '#ffcf40' : 'rgba(255,207,64,.45)'; c.beginPath(); c.arc(p[0], p[1], r, 0, 6.283); c.fill();
      if (i === this.next) { c.strokeStyle = 'rgba(255,207,64,.6)'; c.lineWidth = 2; c.beginPath(); c.arc(p[0], p[1], r * 2, 0, 6.283); c.stroke(); }
    });
    // trail
    if (!this.over) { this.trail.push(this.p.slice()); if (this.trail.length > 60) this.trail.shift(); }
    c.strokeStyle = 'rgba(255,255,255,.55)'; c.lineWidth = 1.5; c.beginPath(); let st = false;
    for (const t of this.trail) { const p = this.proj(cam, t); if (!p || p[2] < 2.5) { st = false; continue; } st ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); st = true; }
    c.stroke();
    this.drawBird(c, cam, COLS[(o.color ?? 0) % COLS.length]);
    // map (top view)
    const MX = W - 112, MY = 10, MS = 100, all = [[0, 0], ...this.food.map(f => [f[0], f[1]])];
    const xs = all.map(p => p[0]), ys = all.map(p => p[1]), x0 = Math.min(...xs) - 5, y0 = Math.min(...ys) - 5, sc = MS / Math.max(Math.max(...xs) - x0 + 5, Math.max(...ys) - y0 + 5);
    c.fillStyle = 'rgba(10,20,40,.55)'; c.fillRect(MX - 4, MY - 4, MS + 8, MS + 8);
    const m = p => [MX + (p[0] - x0) * sc, MY + MS - (p[1] - y0) * sc];
    this.food.forEach((f, i) => { const [x, y] = m(f); c.fillStyle = i < this.next ? '#5fe0a0' : i === this.next ? '#ffcf40' : 'rgba(255,255,255,.5)'; c.fillRect(x - 2, y - 2, 4, 4); });
    const [bx, by] = m(this.p); c.fillStyle = '#ff7aa2'; c.beginPath(); c.arc(bx, by, 3, 0, 6.283); c.fill();
    const air = len(this.v);
    c.fillStyle = '#0b1838'; c.font = '600 15px "Chakra Petch", sans-serif';
    c.fillText(`food ${this.score}/${N_FOOD}   score ${this.total.toFixed(0)}`, 12, 24);
    c.font = '13px "Chakra Petch", sans-serif';
    c.fillText(`height ${this.p[2].toFixed(1)} m   speed ${air.toFixed(1)} m/s   next ${this.dist.toFixed(1)} m`, 12, 44);
    if (this.over) { c.fillStyle = this.over.startsWith('ate') ? '#1c8a52' : '#c0264f'; c.font = '600 15px "Chakra Petch", sans-serif'; c.fillText(this.over, 12, 66); }
  }
}

export default {
  name: 'Bird (3D)',
  inputs: ['fwd speed', 'side speed', 'up speed', 'roll rate', 'pitch rate', 'yaw rate', 'up x', 'up y', 'up z', 'height',
    'food x', 'food y', 'food z', 'food dist', 'L flap', 'R flap', 'L twist', 'R twist', 'L sweep', 'R sweep', 'tail', 'beat sin', 'beat cos'],
  outputs: ['L flap', 'R flap', 'L twist', 'R twist', 'L sweep', 'R sweep', 'tail'],
  scoreName: 'food',
  width: W, height: H,
  maxSteps: 1800,
  Game,
};
