// Drone Gates: fly a two-rotor drone through a course of gates while gusts of wind push it around.
// Side view. Each rotor only pushes along the drone's "up", so to move sideways the drone must tilt, and tilting
// costs height: it has to plan ahead. Gates get narrower, further apart in height and windier along the course;
// from gate 11 on they slide up and down, and gust zones (shaded) hit hard and change fast.
// Inputs: speed, tilt, spin, height, where the next two gates' gaps are, how wide and how fast-moving the next gap is,
// and the wind.
// Outputs: left and right rotor power (-1 = off, 1 = full).
// Reward: +1 per unit of distance flown along the course, +20 per gate, +100 for finishing all gates.
// Hitting a gate, the ground or the ceiling, or flipping over, ends the run with -50.
const W = 520, H = 360, PX = 30; // PX: pixels per world unit; the view is about 17 x 12 units
const DT = 1 / 30, SUB = 2, G = 9.8, MAXT = 9.5, ARM = 0.42, INERTIA = 0.06, CEIL = 11;
const N_GATES = 30, GAP0 = 1.35, GAP1 = 0.78, SPACING = 7, POST = 0.35, R = 0.32; // gap = half height of the opening
const COLS = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8', '#ffe066', '#3fd8d0'];

function rng(seed) { // mulberry32: the same seed gives the same course and the same wind
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let cam = 0; // camera of the main drone, shared with the extra drones drawn on top

class Game {
  constructor(seed) {
    const r = rng(seed);
    this.gates = []; // { x, y (gap centre), gap (half height) }
    let y = 5, x = 8;
    for (let i = 0; i < N_GATES; i++) {
      const k = i / (N_GATES - 1), gap = GAP0 + (GAP1 - GAP0) * k, jump = 1.5 + 4.5 * k, amp = i < 10 ? 0 : 0.4 + 1.2 * k * r();
      y = Math.max(1.2 + gap + amp, Math.min(CEIL - 1.2 - gap - amp, y + (r() * 2 - 1) * jump));
      x += i ? SPACING * (0.65 + 0.7 * r()) : 0; // uneven spacing: a close gate after a big climb is hard
      this.gates.push({ x, y0: y, gap, amp, om: 0.6 + 0.8 * r(), ph: r() * 6.283 });
    }
    this.end = this.gates.at(-1).x + 4;
    // wind: a few slow waves in space and time, stronger further along
    this.waves = Array.from({ length: 4 }, () => ({ kx: 0.08 + r() * 0.25, kt: 0.2 + r() * 0.8, p: r() * 6.283, ax: r() * 2 - 1, ay: (r() * 2 - 1) * 0.5 }));
    this.windGain = 1 + r() * 0.6;
    this.gusts = Array.from({ length: 6 }, () => ({ x: 30 + r() * (this.end - 40), w: 2 + r() * 2.5, a: (r() < 0.5 ? -1 : 1) * (3 + r() * 3), f: 2 + r() * 2, p: r() * 6.283 }));
  }
  gy(g, t) { return g.y0 + g.amp * Math.sin(g.om * t + g.ph); } // gap centre at time t (seconds)
  wind(x, t) {
    const s = this.windGain * (0.8 + 3.2 * Math.max(0, Math.min(1, x / this.end)));
    let wx = 0, wy = 0;
    for (const w of this.waves) { const v = Math.sin(w.kx * x + w.kt * t + w.p); wx += w.ax * v; wy += w.ay * v; }
    wx *= s; wy *= s;
    for (const g of this.gusts) { const e = Math.exp(-(((x - g.x) / g.w) ** 2)); if (e > 0.01) { const v = e * Math.sin(g.f * t + g.p); wx += g.a * v; wy += 0.4 * g.a * e * Math.cos(1.3 * g.f * t + g.p); } }
    return [wx, wy];
  }
  reset() {
    Object.assign(this, { x: 0, y: 5, vx: 0, vy: 0, a: 0, w: 0, t: 0, next: 0, score: 0, over: '', total: 0, thrust: [0.5, 0.5], passT: -99 });
    this.prevX = 0;
    return this.observe();
  }
  observe() {
    const T = this.t * DT, g1 = this.gates[Math.min(this.next, N_GATES - 1)], g2 = this.gates[Math.min(this.next + 1, N_GATES - 1)], [wx, wy] = this.wind(this.x, T);
    return [this.vx / 6, this.vy / 6, this.a, this.w / 4, (this.y - CEIL / 2) / (CEIL / 2),
      Math.min(1, (g1.x - this.x) / SPACING), (this.gy(g1, T) - this.y) / 4, (g1.gap - 1) * 2, g1.amp * g1.om * Math.cos(g1.om * T + g1.ph) / 2,
      (this.gy(g2, T) - this.y) / 6, wx / 5, wy / 5];
  }
  step(out) {
    const tl = MAXT * (Math.max(-1, Math.min(1, out[0])) + 1) / 2, tr = MAXT * (Math.max(-1, Math.min(1, out[1])) + 1) / 2;
    this.thrust = [tl / MAXT, tr / MAXT];
    const dt = DT / SUB;
    for (let k = 0; k < SUB; k++) {
      const [wx, wy] = this.wind(this.x, this.t * DT + k * dt), up = tl + tr, s = Math.sin(this.a), c = Math.cos(this.a);
      // tilt a > 0 leans right: thrust pushes right and less up. Drag makes wind push relative to the air.
      this.vx += (up * s - 0.35 * (this.vx - wx)) * dt;
      this.vy += (up * c - G - 0.35 * (this.vy - wy)) * dt;
      this.w += ((tl - tr) * ARM / INERTIA - 1.5 * this.w) * dt; // more left power tips it right
      this.x += this.vx * dt; this.y += this.vy * dt; this.a += this.w * dt;
    }
    this.t++;
    let reward = Math.max(-1, Math.min(1, this.x - this.prevX)) - 0.01 * (this.thrust[0] + this.thrust[1]), done = false;
    this.prevX = this.x;
    // gates: inside a post's x range, the drone must be within the opening
    const g = this.gates[this.next];
    if (g && Math.abs(this.x - g.x) < POST / 2 + R && Math.abs(this.y - this.gy(g, this.t * DT)) > g.gap - R) this.over = 'hit a gate';
    if (g && this.x > g.x + POST / 2 + R) { this.next++; this.score++; this.passT = this.t; reward += 20; }
    if (this.y < R) this.over = 'crashed';
    else if (this.y > CEIL - R) this.over = 'hit the ceiling';
    else if (Math.abs(this.a) > 1.45) this.over = 'flipped';
    else if (this.x < -3) this.over = 'flew back';
    if (this.over) { reward = -50; done = true; }
    else if (this.next >= N_GATES && this.x > this.end) { reward += 100; done = true; this.over = 'finished!'; }
    this.total += reward;
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing
  draw(c, o = {}) { // o.agentOnly: just the drone (extra drones on one screen); o.color: 0..7
    if (o.agentOnly) return this.drawDrone(c, o.color ?? 0);
    cam += ((this.x - 5) - cam) * (this.t <= 1 ? 1 : 0.15);
    const sx = x => (x - cam) * PX, sy = y => H - 18 - y * PX * (H - 36) / (CEIL * PX), T = this.t * DT;
    this.sx = sx; this.sy = sy;
    const sky = c.createLinearGradient(0, 0, 0, H); // dusk
    sky.addColorStop(0, '#0a0f33'); sky.addColorStop(0.6, '#2a1d52'); sky.addColorStop(1, '#5a2c5e');
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 40; i++) { c.fillStyle = `rgba(220,235,255,${0.25 + 0.5 * ((i * 7) % 10) / 10})`; c.fillRect(((i * 137.5 - cam * 3) % W + W) % W, (i * 41.3) % 150, 1.4, 1.4); }
    // two layers of city skyline, slower than the course (parallax)
    for (const [f, col, hMax, wB] of [[0.25, '#1d1a45', 120, 34], [0.55, '#151236', 80, 26]]) {
      c.fillStyle = col; c.beginPath(); c.moveTo(0, H);
      const off = cam * PX * f, first = Math.floor(off / wB);
      for (let i = first; i < first + W / wB + 2; i++) { const h = 20 + ((i * 2654435761) >>> 0) % hMax, x = i * wB - off; c.lineTo(x, H - h); c.lineTo(x + wB, H - h); }
      c.lineTo(W, H); c.closePath(); c.fill();
    }
    c.fillStyle = '#0d0b24'; c.fillRect(0, sy(0), W, H - sy(0)); // ground and ceiling bands
    c.fillStyle = 'rgba(255,255,255,.06)'; c.fillRect(0, 0, W, sy(CEIL));
    // wind streaks follow the wind where they are
    c.lineWidth = 1.2; c.lineCap = 'round';
    for (let i = 0; i < 46; i++) {
      const wx0 = cam + ((i * 3.7 + T * 1.5) % 18), wy0 = 0.5 + ((i * 2.31) % (CEIL - 1)), [wx, wy] = this.wind(wx0, T), m = Math.hypot(wx, wy);
      if (m < 0.4) continue;
      c.strokeStyle = `rgba(190,220,255,${Math.min(0.45, 0.08 * m)})`;
      c.beginPath(); c.moveTo(sx(wx0), sy(wy0)); c.lineTo(sx(wx0 + wx * 0.22), sy(wy0 + wy * 0.22)); c.stroke();
    }
    for (const g of this.gusts) { // gust zones: a faint band that pulses with the gust
      const x0 = sx(g.x - g.w * 1.5), x1 = sx(g.x + g.w * 1.5);
      if (x1 < 0 || x0 > W) continue;
      const v = Math.abs(Math.sin(g.f * T + g.p)), gr = c.createLinearGradient(x0, 0, x1, 0);
      gr.addColorStop(0, 'rgba(120,200,255,0)'); gr.addColorStop(0.5, `rgba(120,200,255,${0.05 + 0.1 * v})`); gr.addColorStop(1, 'rgba(120,200,255,0)');
      c.fillStyle = gr; c.fillRect(x0, sy(CEIL), x1 - x0, sy(0) - sy(CEIL));
    }
    // gates
    for (let i = 0; i < N_GATES; i++) {
      const g = this.gates[i], x = sx(g.x);
      if (x < -40 || x > W + 40) continue;
      const passed = i < this.next, isNext = i === this.next, glow = passed ? '#5fe0a0' : isNext ? '#ffcf70' : '#8a7dff';
      const gyy = this.gy(g, T), top = sy(gyy + g.gap), bot = sy(gyy - g.gap), pw = POST * PX;
      c.fillStyle = '#3a3474'; c.strokeStyle = 'rgba(200,190,255,.35)'; c.lineWidth = 1;
      c.strokeRect(x - pw / 2, sy(CEIL), pw, top - sy(CEIL)); c.strokeRect(x - pw / 2, bot, pw, sy(0) - bot); c.fillRect(x - pw / 2, sy(CEIL), pw, top - sy(CEIL)); c.fillRect(x - pw / 2, bot, pw, sy(0) - bot);
      c.shadowColor = glow; c.shadowBlur = isNext ? 14 + 6 * Math.sin(T * 6) : 8; c.fillStyle = glow;
      c.fillRect(x - pw / 2 - 2, top - 4, pw + 4, 4); c.fillRect(x - pw / 2 - 2, bot, pw + 4, 4); // lit edges of the opening
      c.fillRect(x - 1, sy(CEIL), 2, top - sy(CEIL)); c.fillRect(x - 1, bot, 2, sy(0) - bot);
      c.shadowBlur = 0;
      c.fillStyle = 'rgba(255,255,255,.55)'; c.font = '600 11px "Chakra Petch", sans-serif'; c.textAlign = 'center';
      c.fillText(String(i + 1) + (g.amp ? ' ↕' : ''), x, sy(CEIL) + 14); c.textAlign = 'left';
    }
    // finish line
    const fx = sx(this.end);
    if (fx < W + 20) for (let k = 0; k < 22; k++) { c.fillStyle = k % 2 ? '#fff' : '#111'; c.fillRect(fx, sy(CEIL) + k * (sy(0) - sy(CEIL)) / 22, 6, (sy(0) - sy(CEIL)) / 22); }
    // trail
    this.trail = this.trail && this.t > 1 ? this.trail : [];
    if (!this.over) this.trail.push([this.x, this.y]);
    if (this.trail.length > 45) this.trail.shift();
    c.lineWidth = 2;
    this.trail.forEach(([x, y], i) => { if (!i) return; const [x0, y0] = this.trail[i - 1]; c.strokeStyle = `rgba(255,207,112,${0.5 * i / this.trail.length})`; c.beginPath(); c.moveTo(sx(x0), sy(y0)); c.lineTo(sx(x), sy(y)); c.stroke(); });
    this.drawDrone(c, o.color ?? 0);
    c.font = '600 15px "Chakra Petch", sans-serif'; c.fillStyle = '#eaf4ff';
    c.fillText(`gates ${this.score}/${N_GATES}   score ${this.total.toFixed(0)}`, 12, 24);
    const [wx] = this.wind(this.x, T); c.fillStyle = 'rgba(190,220,255,.8)'; c.font = '12px "Chakra Petch", sans-serif';
    c.fillText(`wind ${wx >= 0 ? '→' : '←'} ${Math.abs(wx).toFixed(1)}`, 12, 42);
    if (this.over) { c.fillStyle = this.over === 'finished!' ? '#5fe0a0' : '#ff7aa2'; c.font = '600 15px "Chakra Petch", sans-serif'; c.fillText(this.over, 12, 62); }
    if (this.t - this.passT < 12 && !this.over) { c.fillStyle = `rgba(95,224,160,${1 - (this.t - this.passT) / 12})`; c.font = '700 18px "Chakra Petch", sans-serif'; c.fillText('+20', sx(this.x) + 16, sy(this.y) - 16); }
  }
  drawDrone(c, k) {
    const sx = x => (x - cam) * PX, sy = y => H - 18 - y * (H - 36) / CEIL, col = COLS[k % COLS.length], s = PX * 0.9;
    c.save(); c.translate(sx(this.x), sy(this.y)); c.rotate(this.a);
    for (const [side, th] of [[-1, this.thrust[0]], [1, this.thrust[1]]]) { // rotor glow, then the spinning blur
      const rx = side * ARM * s * 1.15;
      if (!this.over && th > 0.05) {
        const gl = c.createRadialGradient(rx, 4, 1, rx, 6, 4 + 9 * th); gl.addColorStop(0, `rgba(140,220,255,${0.55 * th})`); gl.addColorStop(1, 'rgba(140,220,255,0)');
        c.fillStyle = gl; c.beginPath(); c.ellipse(rx, 6, 4 + 3 * th, 4 + 9 * th, 0, 0, 6.283); c.fill();
      }
      c.strokeStyle = '#b8c3e0'; c.lineWidth = 2.5; c.beginPath(); c.moveTo(0, 0); c.lineTo(rx, -4); c.stroke(); // arm
      c.fillStyle = '#5b6684'; c.fillRect(rx - 2, -8, 4, 5); // motor
      const spin = this.over ? 1 : 0.55 + 0.45 * Math.abs(Math.sin(this.t * 1.7 + side));
      c.fillStyle = `rgba(225,235,255,${this.over ? 0.8 : 0.35 + 0.3 * th})`; c.beginPath(); c.ellipse(rx, -9, 11 * spin, 2, 0, 0, 6.283); c.fill();
    }
    const body = c.createLinearGradient(0, -7, 0, 7); body.addColorStop(0, '#e4ebfa'); body.addColorStop(1, '#7d89a8');
    c.fillStyle = body; c.beginPath(); c.roundRect(-11, -6, 22, 11, 5); c.fill();
    c.fillStyle = col; c.fillRect(-11, -1, 22, 3); // coloured band: which drone is which
    c.fillStyle = '#0b1238'; c.beginPath(); c.arc(7, -1, 2.6, 0, 6.283); c.fill(); // camera eye
    c.fillStyle = '#ff7aa2'; c.beginPath(); c.arc(-10, 4, 1.4, 0, 6.283); c.fill(); // tail light
    c.restore();
  }
}

export default {
  name: 'Drone Gates',
  inputs: ['speed x', 'speed y', 'tilt', 'spin', 'height', 'gate dist', 'gate dy', 'gap size', 'gate moving', 'next gate dy', 'wind x', 'wind y'],
  outputs: ['left rotor', 'right rotor'],
  scoreName: 'gates',
  width: W, height: H,
  maxSteps: 1800,
  Game,
};
