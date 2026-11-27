// Flappy Bird.
// Inputs (scaled to about -1..1): bird height, vertical speed, distance to the next pipe, height of the gap.
// Output: flap when > 0. Reward: 0.1 per frame alive, +5 per pipe passed, -1 on crash.
const W = 500, H = 360, FLOOR = 340, BIRD_X = 90, R = 11, PIPE_W = 56, GAP = 112;

function rng(seed) { // mulberry32: the same seed gives the same pipes
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Game {
  constructor(seed) { this.rand = rng(seed); }
  gap() { return 90 + this.rand() * 170; }
  reset() {
    this.y = H / 2; this.vy = 0; this.t = 0; this.score = 0; this.flapT = 99;
    this.pipes = [0, 1, 2].map(i => ({ x: W + 20 + i * 200, g: this.gap(), passed: false }));
    return this.observe();
  }
  next() { return this.pipes.find(p => p.x + PIPE_W > BIRD_X - R) || this.pipes[0]; }
  observe() {
    const p = this.next();
    return [(this.y - H / 2) / (H / 2), (this.vy - 2.5) / 12.5, (p.x - BIRD_X - 310) / 410, (p.g - H / 2) / (H / 2)];
  }
  step(out) {
    if (out[0] > 0) { this.vy = -6.2; this.flapT = 0; }
    this.vy += 0.42; this.y += this.vy; this.t++; this.flapT++;
    let reward = 0.1, crashed = false;
    for (const p of this.pipes) {
      p.x -= 3;
      if (!p.passed && p.x + PIPE_W < BIRD_X - R) { p.passed = true; this.score++; reward += 5; }
      if (BIRD_X + R > p.x && BIRD_X - R < p.x + PIPE_W && (this.y - R < p.g - GAP / 2 || this.y + R > p.g + GAP / 2)) crashed = true;
    }
    if (this.pipes[0].x < -PIPE_W) { this.pipes.shift(); this.pipes.push({ x: this.pipes[1].x + 200, g: this.gap(), passed: false }); }
    if (this.y < R || this.y > FLOOR - R) crashed = true;
    if (crashed) reward -= 1;
    return { obs: this.observe(), reward, done: crashed };
  }

  // ------------------------------------------------------------ drawing
  draw(c, o = {}) { // o.agentOnly: just the bird (extra birds on one screen); o.color: 0..3 picks its colours
    if (o.agentOnly) return this.drawBird(c, o.color);
    const t = this.t;
    const sky = c.createLinearGradient(0, 0, 0, FLOOR);
    sky.addColorStop(0, '#050a24'); sky.addColorStop(1, '#16246a');
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 46; i++) { // slow stars
      const sx = ((i * 97.3 - t * 0.15) % W + W) % W, sy = (i * 53.7) % (FLOOR - 120);
      c.fillStyle = `rgba(220,235,255,${0.25 + 0.5 * ((i * 7) % 10) / 10})`;
      c.fillRect(sx, sy, i % 5 ? 1.2 : 2, i % 5 ? 1.2 : 2);
    }
    c.fillStyle = 'rgba(255,240,200,.9)'; c.beginPath(); c.arc(410, 62, 20, 0, 6.283); c.fill(); // moon
    c.fillStyle = '#0f1a4d'; hills(c, t * 0.4, 0.012, 255, 26);
    c.fillStyle = '#0c1440'; hills(c, t * 1.0, 0.021, 290, 18);
    for (const p of this.pipes) { pipe(c, p.x, 0, p.g - GAP / 2, true); pipe(c, p.x, p.g + GAP / 2, FLOOR - p.g - GAP / 2, false); }
    const gr = c.createLinearGradient(0, FLOOR, 0, H);
    gr.addColorStop(0, '#2a3f8f'); gr.addColorStop(1, '#141f52');
    c.fillStyle = gr; c.fillRect(0, FLOOR, W, H - FLOOR);
    c.fillStyle = 'rgba(111,195,255,.18)';
    for (let x = -(t * 3) % 24; x < W; x += 24) c.fillRect(x, FLOOR + 6, 12, 3);
    c.fillStyle = '#6fc3ff'; c.fillRect(0, FLOOR, W, 2);
    this.drawBird(c, o.color);
    c.font = '600 34px "Chakra Petch", sans-serif'; c.textAlign = 'center';
    c.fillStyle = 'rgba(0,0,0,.35)'; c.fillText(this.score, W / 2 + 2, 52);
    c.fillStyle = '#eaf4ff'; c.fillText(this.score, W / 2, 50); c.textAlign = 'left';
  }
  drawBird(c, k = 0) {
    const [hi, lo, wingC] = BIRD_COLORS[k % BIRD_COLORS.length];
    c.save(); c.translate(BIRD_X, this.y); c.rotate(Math.max(-0.5, Math.min(1.1, this.vy * 0.08)));
    c.fillStyle = lo + '30'; c.beginPath(); c.arc(0, 0, R * 2, 0, 6.283); c.fill();
    const body = c.createRadialGradient(-3, -4, 2, 0, 0, R + 2);
    body.addColorStop(0, hi); body.addColorStop(1, lo);
    c.fillStyle = body; c.beginPath(); c.ellipse(0, 0, R + 2, R, 0, 0, 6.283); c.fill();
    const wing = this.flapT < 6 ? -7 : 3; // wing up right after a flap
    c.fillStyle = wingC; c.beginPath(); c.ellipse(-4, 1, 7, 4, wing * 0.12, 0, 6.283); c.fill();
    c.fillStyle = '#fff'; c.beginPath(); c.arc(5, -4, 4.2, 0, 6.283); c.fill();
    c.fillStyle = '#071030'; c.beginPath(); c.arc(6.4, -4, 2, 0, 6.283); c.fill();
    c.fillStyle = '#ff7a52'; c.beginPath(); c.moveTo(10, -1); c.lineTo(18, 2); c.lineTo(10, 5); c.closePath(); c.fill();
    c.restore();
  }
}

const BIRD_COLORS = [['#ffe7a8', '#f5a83c', '#e8892a'], ['#d6f1ff', '#6fc3ff', '#3a8fd6'],
  ['#ffd9e5', '#ff7aa2', '#d9507c'], ['#d9ffe6', '#5fe0a0', '#2fae73'], ['#efe2ff', '#b48cff', '#8a5fd6'], ['#ffffff', '#e8ecf8', '#a9b4d0']]; // gold, blue, pink, green, violet, silver

function hills(c, off, f, base, amp) {
  c.beginPath(); c.moveTo(0, FLOOR);
  for (let x = 0; x <= W; x += 10) c.lineTo(x, base - amp * (Math.sin((x + off) * f) + 0.5 * Math.sin((x + off) * f * 2.3)));
  c.lineTo(W, FLOOR); c.closePath(); c.fill();
}

function pipe(c, x, y, h, top) {
  if (h <= 0) return;
  const g = c.createLinearGradient(x, 0, x + PIPE_W, 0);
  g.addColorStop(0, '#1d3d8f'); g.addColorStop(0.35, '#3f6fd6'); g.addColorStop(1, '#16307a');
  c.fillStyle = g; c.fillRect(x, y, PIPE_W, h);
  const cy = top ? y + h - 16 : y; // lip on the gap side
  c.fillRect(x - 4, cy, PIPE_W + 8, 16);
  c.fillStyle = 'rgba(111,195,255,.55)'; c.fillRect(x - 4, top ? cy + 14 : cy, PIPE_W + 8, 2);
}

export default {
  name: 'Flappy Bird',
  inputs: ['bird y', 'speed', 'pipe dx', 'gap y'],
  outputs: ['flap'],
  scoreName: 'pipes',
  width: W, height: H,
  maxSteps: 3000,
  maxFitness: 3000 * 0.1 + 43 * 5, // a perfect run (515): reaching it as an average triggers a snapshot
  Game,
};
