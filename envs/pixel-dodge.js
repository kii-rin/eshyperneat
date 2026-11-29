// Pixel Dodge: the brains get no sensors, only pixels: a 16 x 16 camera picture (256 inputs, row by row from the top).
// The camera rides on the ship, so the ship is always in the middle of the picture and beyond the screen's edges
// it sees wall. (With a fixed camera the same rock means "go left" or "go right" depending on where the ship is,
// and in tests no method learned that in 5 minutes.)
// Pixel values: rock and wall 1, coin -1, your ship 0.5, empty 0. A ship two pixels wide at the bottom dodges falling rocks
// and catches coins. Rocks fall faster and come more often over time, and later some are two pixels wide.
// Output: move (below -0.33 left, above 0.33 right, otherwise stay).
// Reward: +0.05 per frame alive, +5 per coin; hitting a rock ends the run with -10.
const N = 16, W = 520, H = 360, CELL = 20, OX = 20, OY = 20;
const COLS = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8', '#ffe066', '#3fd8d0'];

function rng(seed) { // mulberry32: the same seed gives the same rain of rocks and coins, whatever the ship does
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Game {
  constructor(seed) { this.seed = seed; }
  reset() {
    this.r = rng(this.seed); this.t = 0; this.ship = 7; this.objs = []; this.score = 0; this.over = ''; this.total = 0; this.flash = -99;
    this.px = new Float64Array(N * N);
    return this.observe();
  }
  observe() { // the camera picture, exactly as the brain sees it: column 7 and 8 are always the ship
    const p = this.px, off = this.ship - 7; // world column = picture column + off
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = i + off; p[j * N + i] = x < 0 || x >= N ? 1 : 0; }
    for (const o of this.objs) {
      const row = Math.floor(o.y);
      if (row < 0 || row >= N) continue;
      for (let k = 0; k < o.w; k++) { const i = o.x + k - off; if (i >= 0 && i < N) p[row * N + i] = o.coin ? -1 : 1; }
    }
    p[(N - 1) * N + 7] = 0.5; p[(N - 1) * N + 8] = 0.5;
    return Array.from(p);
  }
  step(out) {
    const a = out[0];
    this.ship = Math.max(0, Math.min(N - 2, this.ship + (a > 0.33 ? 1 : a < -0.33 ? -1 : 0)));
    const k = Math.min(1, this.t / 1500), speed = 0.3 + 0.4 * k, r = this.r;
    for (const o of this.objs) o.y += speed;
    // new rocks and coins appear at the top (drawn from the seed only, so every brain gets the same rain)
    if (r() < 0.1 + 0.15 * k) { const w = r() < 0.3 * k ? 2 : 1; this.objs.push({ x: Math.floor(r() * (N - w + 1)), y: 0, w, coin: false }); }
    if (r() < 0.04) this.objs.push({ x: Math.floor(r() * N), y: 0, w: 1, coin: true });
    let reward = 0.05, done = false;
    for (const o of this.objs) {
      if (Math.floor(o.y) !== N - 1 || o.hit) continue;
      if (o.x + o.w - 1 < this.ship || o.x > this.ship + 1) continue;
      o.hit = true;
      if (o.coin) { reward += 5; this.score++; this.flash = this.t; }
      else { this.over = 'hit a rock'; }
    }
    this.objs = this.objs.filter(o => o.y < N && !(o.hit && o.coin));
    this.t++;
    if (this.over) { reward = -10; done = true; }
    this.total += reward;
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing
  cell(c, x, y, col, hi, lo) { // one chunky pixel with a bevel
    const X = OX + x * CELL, Y = OY + y * CELL;
    c.fillStyle = col; c.fillRect(X, Y, CELL, CELL);
    c.fillStyle = hi; c.fillRect(X, Y, CELL, 3); c.fillRect(X, Y, 3, CELL);
    c.fillStyle = lo; c.fillRect(X, Y + CELL - 3, CELL, 3); c.fillRect(X + CELL - 3, Y, 3, CELL);
  }
  draw(c, o = {}) { // o.agentOnly: just the ship (extra players on one screen); o.color: 0..7
    if (o.agentOnly) {
      if (this.over) return;
      c.globalAlpha = 0.75; c.fillStyle = COLS[(o.color ?? 0) % COLS.length];
      c.fillRect(OX + this.ship * CELL + 2, OY + (N - 1) * CELL + 6, CELL * 2 - 4, CELL - 8); c.globalAlpha = 1;
      return;
    }
    c.fillStyle = '#0b0f26'; c.fillRect(0, 0, W, H);
    // the screen
    c.fillStyle = '#121a44'; c.fillRect(OX, OY, N * CELL, N * CELL);
    c.fillStyle = 'rgba(255,255,255,.035)';
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if ((i + j) % 2) c.fillRect(OX + i * CELL, OY + j * CELL, CELL, CELL);
    for (const ob of this.objs) {
      const row = Math.floor(ob.y);
      if (row < 0 || row >= N) continue;
      for (let k = 0; k < ob.w; k++) {
        if (ob.coin) {
          this.cell(c, ob.x + k, row, '#f2c230', '#ffe98a', '#a87a10');
          c.fillStyle = '#fff6c0'; c.fillRect(OX + (ob.x + k) * CELL + 8, OY + row * CELL + 5, 4, 10);
        } else this.cell(c, ob.x + k, row, '#a0573a', '#d4845c', '#5c2c1c');
      }
    }
    if (!this.over || this.t % 6 < 3) {
      this.cell(c, this.ship, N - 1, '#45d3ff', '#b5efff', '#1a7fa8'); this.cell(c, this.ship + 1, N - 1, '#45d3ff', '#b5efff', '#1a7fa8');
      c.fillStyle = '#0b2a52'; c.fillRect(OX + this.ship * CELL + 14, OY + (N - 1) * CELL + 6, 12, 6); // cockpit
    }
    if (this.over) { c.fillStyle = 'rgba(255,90,110,.25)'; c.fillRect(OX, OY, N * CELL, N * CELL); }
    if (this.t - this.flash < 6) { c.fillStyle = `rgba(255,230,120,${0.25 * (1 - (this.t - this.flash) / 6)})`; c.fillRect(OX, OY, N * CELL, N * CELL); }
    c.fillStyle = 'rgba(0,0,0,.18)'; for (let y = OY; y < OY + N * CELL; y += 4) c.fillRect(OX, y, N * CELL, 1); // scanlines
    c.strokeStyle = '#3a4a8a'; c.lineWidth = 3; c.strokeRect(OX - 2, OY - 2, N * CELL + 4, N * CELL + 4);
    // side panel: the raw inputs and the score
    const PX0 = OX + N * CELL + 24, S = 8;
    c.font = '600 12px "Chakra Petch", sans-serif'; c.fillStyle = '#8ea3d6'; c.fillText('WHAT THE BRAIN SEES', PX0, 30);
    const p = this.px || [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const v = p[j * N + i] || 0;
      c.fillStyle = `rgb(${Math.round(128 + 127 * v)},${Math.round(128 + 127 * v)},${Math.round(128 + 127 * v)})`;
      c.fillRect(PX0 + i * S, 40 + j * S, S, S);
    }
    c.strokeStyle = '#3a4a8a'; c.lineWidth = 1; c.strokeRect(PX0 - 0.5, 39.5, N * S + 1, N * S + 1);
    c.font = '11px "Chakra Petch", sans-serif'; c.fillStyle = '#6f84b8';
    c.fillText('camera on the ship: white =', PX0, 40 + N * S + 16); c.fillText('rock or wall, black = coin', PX0, 40 + N * S + 30);
    c.font = '600 16px "Chakra Petch", sans-serif'; c.fillStyle = '#ffe066'; c.fillText(`coins ${this.score}`, PX0, 238);
    c.fillStyle = '#eaf4ff'; c.fillText(`time ${(this.t / 30).toFixed(1)} s`, PX0, 260);
    c.fillStyle = '#b9c6ea'; c.font = '13px "Chakra Petch", sans-serif'; c.fillText(`score ${this.total.toFixed(1)}`, PX0, 280);
    c.fillText(`speed ${(0.3 + 0.4 * Math.min(1, this.t / 1500)).toFixed(2)}`, PX0, 298);
    if (this.over) { c.fillStyle = '#ff7aa2'; c.font = '600 15px "Chakra Petch", sans-serif'; c.fillText(this.over, PX0, 322); }
  }
}

export default {
  name: 'Pixel Dodge',
  inputs: Array.from({ length: N * N }, (_, i) => ''), // no named sensors: just pixels
  grid: [N, N], // the brain view draws the inputs as a picture
  outputs: ['move'],
  scoreName: 'coins',
  width: W, height: H,
  maxSteps: 2000,
  Game,
};
