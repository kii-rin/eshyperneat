// Lunar Lander: land softly on the pad between the flags. Simple 2D rigid-body physics written for this page;
// the scoring follows Gymnasium's LunarLanderContinuous, so ~200 means solved.
// Inputs: position, speed, tilt, spin, and whether each leg touches the ground.
// Outputs: main engine (fires above 0, 50-100% power) and side engines (left below -0.5, right above 0.5).
// Reward: getting closer, slower and more upright pays; each leg touching +10; fuel costs a little;
// crashing or flying off -100; coming to rest +100.
const W = 500, H = 360, S = 25, DT = 1 / 30, G = -5; // S: pixels per world unit; world x is -10..10
const PAD_HALF = 2, LEG = [[-0.62, -0.72], [0.62, -0.72]], HULL = [[-0.5, -0.4], [0.5, -0.4], [0.45, 0.45], [-0.45, 0.45]];

function rng(seed) { // mulberry32: the same seed gives the same moon and the same push
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Game {
  constructor(seed) { this.rand = rng(seed); }
  reset() {
    const r = this.rand;
    this.padY = 2.2; // terrain: 11 points from x = -10 to 10, flat around the pad
    this.hs = Array.from({ length: 11 }, (_, i) => (Math.abs(-10 + 2 * i) <= PAD_HALF ? this.padY : 0.8 + r() * 3.4));
    this.x = (r() - 0.5) * 2; this.y = 12.5; this.vx = (r() - 0.5) * 3; this.vy = -r() * 1.5; // a random push
    this.a = 0; this.w = (r() - 0.5) * 0.6; this.t = 0; this.score = 0; this.legs = [0, 0];
    this.main = 0; this.side = 0; this.rest = 0; this.over = ''; this.total = 0;
    this.prev = this.shaping();
    return this.observe();
  }
  ground(x) {
    const f = Math.max(0, Math.min(9.999, (x + 10) / 2)), i = Math.floor(f);
    return this.hs[i] + (this.hs[i + 1] - this.hs[i]) * (f - i);
  }
  toWorld([px, py]) { const c = Math.cos(this.a), s = Math.sin(this.a); return [this.x + px * c - py * s, this.y + px * s + py * c]; }
  observe() {
    return [this.x / 10, (this.y - this.padY) / 10, this.vx / 5, this.vy / 5, this.a, this.w / 2, this.legs[0], this.legs[1]];
  }
  shaping() {
    const o = this.observe();
    return -100 * Math.hypot(o[0], o[1]) - 100 * Math.hypot(o[2], o[3]) - 100 * Math.abs(o[4]) + 10 * o[6] + 10 * o[7];
  }
  step(out) {
    const m = out[0] > 0 ? 0.5 + 0.5 * Math.min(1, out[0]) : 0, sd = Math.abs(out[1]) > 0.5 ? Math.sign(out[1]) : 0;
    this.main = m; this.side = sd; this.t++;
    const c = Math.cos(this.a), s = Math.sin(this.a);
    let ax = -s * 10 * m + c * 1.2 * sd, ay = c * 10 * m + s * 1.2 * sd + G; // main pushes along the body's up, side along its x
    this.vx += ax * DT; this.vy += ay * DT;
    this.w += -1.6 * sd * DT; this.w *= 0.995;
    this.x += this.vx * DT; this.y += this.vy * DT; this.a += this.w * DT;
    // ground contact
    const feet = LEG.map(p => this.toWorld(p));
    this.legs = feet.map(([fx, fy]) => (fy <= this.ground(fx) + 0.03 ? 1 : 0));
    const pen = Math.max(...feet.map(([fx, fy]) => this.ground(fx) - fy));
    let crashed = HULL.some(p => { const [hx, hy] = this.toWorld(p); return hy <= this.ground(hx); });
    if (pen > 0) { // legs hit the ground: too fast or too tilted is a crash, otherwise the legs absorb it
      if (this.vy < -3 || Math.abs(this.a) > 0.8) crashed = true;
      this.y += pen;
      if (this.vy < 0) this.vy = 0;
      this.vx *= 0.85; this.w *= 0.6;
      if (Math.abs(this.a) < 0.8) this.a *= 0.88; // settling onto its legs
    }
    const sh = this.shaping();
    let reward = sh - this.prev - 0.3 * m - 0.03 * Math.abs(sd);
    this.prev = sh;
    let done = false;
    if (crashed) { reward = -100; done = true; this.over = 'crashed'; }
    else if (Math.abs(this.x) > 10 || this.y > 16) { reward = -100; done = true; this.over = 'lost'; }
    else if (this.legs[0] && this.legs[1] && Math.hypot(this.vx, this.vy) < 0.15 && Math.abs(this.w) < 0.1) {
      if (++this.rest > 15) { reward += 100; done = true; this.over = 'landed'; this.score = 1; }
    } else this.rest = 0;
    this.total += reward;
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing
  draw(c, o = {}) { // o.agentOnly: just the lander (extra landers on one screen); o.color: 0..4
    if (o.agentOnly) return this.drawLander(c, o.color);
    const sky = c.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#03061a'); sky.addColorStop(1, '#0b1238');
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 70; i++) {
      c.fillStyle = `rgba(220,235,255,${0.2 + 0.6 * ((i * 7) % 10) / 10})`;
      c.fillRect((i * 137.5) % W, (i * 71.3) % (H - 120), i % 6 ? 1.2 : 2, i % 6 ? 1.2 : 2);
    }
    c.fillStyle = '#3a6fd6'; c.beginPath(); c.arc(420, 58, 16, 0, 6.283); c.fill(); // a distant planet
    c.fillStyle = 'rgba(111,195,255,.35)'; c.beginPath(); c.arc(414, 53, 7, 0, 6.283); c.fill();
    const g = c.createLinearGradient(0, H - 120, 0, H);
    g.addColorStop(0, '#5b6684'); g.addColorStop(1, '#262c42');
    c.fillStyle = g; c.beginPath(); c.moveTo(0, H);
    this.hs.forEach((h, i) => c.lineTo(i * 2 * S, H - h * S));
    c.lineTo(W, H); c.closePath(); c.fill();
    c.fillStyle = 'rgba(0,0,0,.18)';
    for (let i = 0; i < 14; i++) { const cx = (i * 97) % W, cy = H - 18 - (i * 23) % 40; c.beginPath(); c.ellipse(cx, cy, 6 + i % 4 * 3, 2 + i % 3, 0, 0, 6.283); c.fill(); }
    const px0 = (10 - PAD_HALF) * S, px1 = (10 + PAD_HALF) * S, py = H - this.padY * S;
    c.fillStyle = '#c8d4f0'; c.fillRect(px0, py - 2, px1 - px0, 3);
    for (const fx of [px0, px1]) { // flags
      c.fillStyle = '#c8d4f0'; c.fillRect(fx - 1, py - 26, 2, 24);
      c.fillStyle = '#ffcf70'; c.beginPath(); c.moveTo(fx + 1, py - 26); c.lineTo(fx + 13, py - 22); c.lineTo(fx + 1, py - 18); c.closePath(); c.fill();
    }
    this.drawLander(c, o.color);
    c.font = '600 15px "Chakra Petch", sans-serif'; c.fillStyle = '#eaf4ff';
    c.fillText(`score ${this.total.toFixed(0)}`, 12, 24);
    if (this.over) { c.fillStyle = this.over === 'landed' ? '#5fe0a0' : '#ff7aa2'; c.fillText(this.over, 12, 44); }
  }
  drawLander(c, k = 0) {
    const col = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8'][k % 6];
    c.save(); c.translate((this.x + 10) * S, H - this.y * S); c.rotate(-this.a); c.scale(S, -S); c.lineJoin = 'round';
    if (this.main > 0 && !this.over) { // main flame, flickering
      const L = 0.5 + 0.9 * this.main * (0.85 + 0.3 * Math.random());
      c.fillStyle = 'rgba(255,207,112,.9)'; c.beginPath(); c.moveTo(-0.2, -0.45); c.lineTo(0.2, -0.45); c.lineTo(0, -0.45 - L); c.closePath(); c.fill();
      c.fillStyle = 'rgba(255,255,255,.8)'; c.beginPath(); c.moveTo(-0.09, -0.45); c.lineTo(0.09, -0.45); c.lineTo(0, -0.45 - L * 0.5); c.closePath(); c.fill();
    }
    if (this.side && !this.over) { // side puff
      const sx = -this.side * 0.55;
      c.fillStyle = 'rgba(220,235,255,.75)'; c.beginPath(); c.arc(sx, 0.3, 0.13, 0, 6.283); c.fill();
    }
    c.strokeStyle = '#c8d4f0'; c.lineWidth = 0.08; // legs with foot pads
    for (const [fx, fy] of LEG) { c.beginPath(); c.moveTo(fx * 0.55, -0.25); c.lineTo(fx, fy); c.stroke(); c.beginPath(); c.moveTo(fx - 0.14, fy); c.lineTo(fx + 0.14, fy); c.stroke(); }
    c.fillStyle = '#8f9bb8'; c.beginPath(); c.moveTo(-0.2, -0.4); c.lineTo(0.2, -0.4); c.lineTo(0.27, -0.56); c.lineTo(-0.27, -0.56); c.closePath(); c.fill(); // engine bell
    const body = c.createLinearGradient(-0.5, 0, 0.5, 0);
    body.addColorStop(0, '#9aa6c4'); body.addColorStop(0.5, '#e4ebfa'); body.addColorStop(1, '#7d89a8');
    c.fillStyle = body; c.beginPath();
    HULL.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); c.fill();
    c.fillStyle = col; c.fillRect(-0.5, -0.1, 1, 0.14); // coloured band: which lander is which
    c.fillStyle = '#0b1238'; c.beginPath(); c.arc(0, 0.2, 0.17, 0, 6.283); c.fill(); // window
    c.fillStyle = 'rgba(111,195,255,.55)'; c.beginPath(); c.arc(-0.05, 0.24, 0.07, 0, 6.283); c.fill();
    c.restore();
  }
}

export default {
  name: 'Lunar Lander',
  inputs: ['x', 'height', 'speed x', 'speed y', 'tilt', 'spin', 'left leg', 'right leg'],
  outputs: ['main engine', 'side engines'],
  scoreName: 'landings',
  width: W, height: H,
  maxSteps: 1000,
  Game,
};
