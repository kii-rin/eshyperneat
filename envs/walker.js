// Walker: a two-legged robot that must walk as far as it can over bumpy ground without falling.
// Physics (simple and stable): the pose comes from the joint angles, built outward from the foot on the ground.
// Each joint is a servo that turns toward the angle the brain asks for, at most 0.12 rad per frame. The one free
// motion is tipping: when the body's weight passes beyond the support foot's toe or heel, the whole robot rotates
// around that edge and falls, unless the swinging foot lands first and becomes the new support.
// Scoring in the spirit of Gymnasium's BipedalWalker: progress pays, falling costs -100, effort costs a little;
// reaching the finish (~60 m) is worth about 300.
// Inputs: torso tilt and spin, hip speed and height, four joint angles and speeds, foot contacts, ground ahead.
// Outputs: target angle for each hip and knee (left hip, left knee, right hip, right knee).
const W = 500, H = 360, DT = 1 / 30, GRAV = 9.8, END = 62, PX = 60; // PX: pixels per metre
const L_TORSO = 0.7, L_THIGH = 0.55, L_SHIN = 0.55, HEEL = 0.07, TOE = 0.2; // ankle sits a quarter along the foot
const HIP = [-0.7, 1.1], KNEE = [-1.7, -0.02]; // servo ranges (rad): hip relative to the torso's line, knee bend
const MASS = { torso: 3, thigh: 1, shin: 1, foot: 0.3 };

function rng(seed) { // mulberry32: the same seed gives the same ground
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
const down = (th, L) => [L * Math.sin(th), -L * Math.cos(th)]; // a limb of length L pointing down, turned by th

class Game {
  constructor(seed) { this.rand = rng(seed); }
  reset() {
    const r = this.rand; // ground: flat start, then bumps that grow a little
    this.gh = Array.from({ length: 80 }, (_, i) => (i < 4 ? 0 : 0.3 * Math.min(1, i / 40) * (r() - 0.5) + 0.1 * Math.sin(i * 0.7 + r())));
    // joints: [L hip, L knee, R hip, R knee]; the left foot starts as support, slightly ahead
    this.q = [0.12, -0.08, -0.12, -0.08]; this.target = this.q.slice(); this.qv = [0, 0, 0, 0];
    this.stance = 0; this.ankle = 0; this.tip = 0; this.tipV = 0; this.lifted = false;
    this.t = 0; this.score = 0; this.fell = false; this.view = 0; this.contact = [1, 0];
    this.pose();
    this.startX = this.p[1].x; this.lastX = this.startX; this.lastTilt = this.tilt; this.prevHip = [this.p[1].x, this.p[1].y];
    return this.observe();
  }
  ground(x) {
    const f = Math.max(0, Math.min(78.999, x + 2)), i = Math.floor(f); // one bump point per metre, from x = -2
    return this.gh[i] + (this.gh[i + 1] - this.gh[i]) * (f - i);
  }
  /** Build every point from the support foot (flat on the ground), then tip it around the pivot edge. */
  pose() {
    const s = this.stance, o = 1 - s, [hs, ks, hw, kw] = s === 0 ? this.q : [this.q[2], this.q[3], this.q[0], this.q[1]];
    const add = (a, [dx, dy]) => [a[0] + dx, a[1] + dy], gy = this.ground(this.ankle);
    const heelS = [this.ankle - HEEL, gy], toeS = [this.ankle + TOE, gy];
    const kneeS = [this.ankle, gy + L_SHIN]; // support shin stands straight up from its flat foot
    const thT = -ks, hip = add(kneeS, down(thT, -L_THIGH)); // knee angle = shin - thigh, shin angle 0
    const dn = thT - hs, top = add(hip, down(dn, -L_TORSO)); // hip angle = thigh - torso's down line
    const thW = dn + hw, kneeW = add(hip, down(thW, L_THIGH)), shW = thW + kw, ankW = add(kneeW, down(shW, L_SHIN));
    const fwd = [Math.cos(shW), Math.sin(shW)], heelW = add(ankW, [-HEEL * fwd[0], -HEEL * fwd[1]]), toeW = add(ankW, [TOE * fwd[0], TOE * fwd[1]]);
    let pts = { top, hip, kneeS, heelS, toeS, kneeW, heelW, toeW };
    // the body leans over the support ankle (tip > 0: forward); the support foot stays flat
    const piv = [this.ankle, gy], c = Math.cos(-this.tip), sn = Math.sin(-this.tip);
    for (const k in pts) {
      if (k === 'heelS' || k === 'toeS') continue;
      const [x, y] = pts[k], dx = x - piv[0], dy = y - piv[1]; pts[k] = [piv[0] + dx * c - dy * sn, piv[1] + dx * sn + dy * c];
    }
    const P = (x, y) => ({ x, y }); // 0 top, 1 hip, 2 L knee, 3 L heel, 4 R knee, 5 R heel, 6 L toe, 7 R toe
    const L = s === 0 ? ['kneeS', 'heelS', 'toeS'] : ['kneeW', 'heelW', 'toeW'], R = s === 0 ? ['kneeW', 'heelW', 'toeW'] : ['kneeS', 'heelS', 'toeS'];
    this.p = [P(...pts.top), P(...pts.hip), P(...pts[L[0]]), P(...pts[L[1]]), P(...pts[R[0]]), P(...pts[R[1]]), P(...pts[L[2]]), P(...pts[R[2]])];
    this.tilt = wrap(Math.atan2(pts.top[0] - pts.hip[0], pts.top[1] - pts.hip[1])); // 0 = upright, + = leaning forward
    const mid = (a, b, m) => [(a[0] + b[0]) / 2 * m, (a[1] + b[1]) / 2 * m]; // centre of mass
    const ankS = [this.ankle, gy], parts = [mid(top, hip, MASS.torso), mid(hip, kneeS, MASS.thigh), mid(kneeS, ankS, MASS.shin), mid(heelS, toeS, MASS.foot),
      mid(hip, kneeW, MASS.thigh), mid(kneeW, ankW, MASS.shin), mid(heelW, toeW, MASS.foot)];
    const M = MASS.torso + 2 * (MASS.thigh + MASS.shin + MASS.foot);
    let cx = 0, cy = 0;
    for (const [x, y] of parts) { cx += x; cy += y; }
    this.com = [cx / M, cy / M]; // before tipping, relative to the flat support foot
    this.support = [heelS[0], toeS[0]];
  }
  observe() {
    const p = this.p, hip = p[1], gx = this.ground(hip.x);
    const vx = (hip.x - this.prevHip[0]) / DT, vy = (hip.y - this.prevHip[1]) / DT;
    return [this.tilt, (this.tilt - this.lastTilt) / DT / 4, vx / 2, vy / 2, (hip.y - gx - 1) * 2,
      ...this.q, ...this.qv.map(v => v / 4), this.contact[0], this.contact[1],
      (this.ground(hip.x + 0.8) - gx) * 3, (this.ground(hip.x + 1.6) - gx) * 3];
  }
  step(out) {
    const lerp = (r, v) => r[0] + (r[1] - r[0]) * (Math.max(-1, Math.min(1, v)) + 1) / 2;
    const tg = [lerp(HIP, out[0]), lerp(KNEE, out[1]), lerp(HIP, out[2]), lerp(KNEE, out[3])];
    let effort = 0;
    for (let j = 0; j < 4; j++) { // servos with a speed limit
      const d = Math.max(-0.12, Math.min(0.12, tg[j] - this.q[j]));
      this.q[j] += d; this.qv[j] = d / DT; effort += Math.abs(d);
    }
    this.target = tg;
    this.prevHip = [this.p[1].x, this.p[1].y]; this.lastTilt = this.tilt;
    // the body is an inverted pendulum on the support ankle: gravity tips it, a weak ankle spring resists a little
    this.pose();
    const [cx, cy] = this.com, gy = this.ground(this.ankle), dx = cx - this.ankle, dy = Math.max(0.2, cy - gy), r = Math.hypot(dx, dy);
    const rot = Math.atan2(dx, dy) + this.tip; // lean of the weight over the ankle
    this.tipV += (GRAV * Math.sin(rot) / r - 6 * this.tip - 1.5 * this.tipV) * DT;
    this.tip += this.tipV * DT;
    this.pose();
    // the swinging foot: once lifted, touching the ground makes it the new support foot
    const sw = this.stance === 0 ? [this.p[5], this.p[7]] : [this.p[3], this.p[6]];
    const low = Math.min(sw[0].y - this.ground(sw[0].x), sw[1].y - this.ground(sw[1].x));
    if (low > 0.03) this.lifted = true;
    this.contact = this.stance === 0 ? [1, low <= 0.01 ? 1 : 0] : [low <= 0.01 ? 1 : 0, 1];
    if (this.lifted && low <= 0) { // step: the swinging foot lands flat and becomes the support; the body keeps its pose
      const s = this.stance, knee = s === 0 ? this.p[4] : this.p[2], heel = sw[0], toe = sw[1];
      const ax = heel.x + (toe.x - heel.x) * HEEL / (HEEL + TOE), ay = this.ground(ax);
      this.stance = 1 - s; this.ankle = ax; this.lifted = false;
      this.tip = Math.atan2(knee.x - ax, knee.y - ay); // the new support shin's lean
      this.tipV *= 0.6; // some momentum is lost in the landing
      this.pose();
    }
    this.t++;
    const hip = this.p[1], x = hip.x;
    let reward = 5 * (x - this.lastX) - 0.02 * effort - 0.05 * Math.abs(this.tilt);
    this.lastX = x; this.score = Math.max(this.score, Math.floor(x - this.startX));
    this.view += (x - this.view) * 0.12;
    let done = false;
    const knees = [this.p[2], this.p[4]].some(k => k.y < this.ground(k.x));
    if (this.fell || hip.y - this.ground(hip.x) < 0.45 || Math.abs(this.tilt) > 1.2 || Math.abs(this.tip) > 1.1 || knees) {
      reward = -100; done = true; this.fell = true;
    } else if (x > END) done = true;
    return { obs: this.observe(), reward, done };
  }

  // ------------------------------------------------------------ drawing
  draw(c, o = {}) { // o.agentOnly: just the robot; o.view: camera x of the main robot; o.color: 0..4
    const cam = o.view ?? this.view, sx = x => W * 0.35 + (x - cam) * PX, sy = y => H - 70 - y * PX;
    if (o.agentOnly) return this.drawRobot(c, o.color, sx, sy);
    const sky = c.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#0a1438'); sky.addColorStop(1, '#2a2f6b');
    c.fillStyle = sky; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 40; i++) {
      c.fillStyle = `rgba(220,235,255,${0.2 + 0.5 * ((i * 7) % 10) / 10})`;
      c.fillRect(((i * 131 - cam * 4) % W + W) % W, (i * 53) % 150, 1.4, 1.4);
    }
    c.fillStyle = '#1b2257'; c.beginPath(); c.moveTo(0, H); // far hills, slow
    for (let x = 0; x <= W; x += 10) c.lineTo(x, H - 130 - 30 * Math.sin((x + cam * 12) * 0.012) - 14 * Math.sin((x + cam * 12) * 0.031));
    c.lineTo(W, H); c.closePath(); c.fill();
    const g = c.createLinearGradient(0, H - 110, 0, H);
    g.addColorStop(0, '#3d4a8c'); g.addColorStop(1, '#161c45');
    c.fillStyle = g; c.beginPath(); c.moveTo(0, H);
    for (let x = 0; x <= W; x += 6) { const wx = cam + (x - W * 0.35) / PX; c.lineTo(x, sy(this.ground(wx))); }
    c.lineTo(W, H); c.closePath(); c.fill();
    c.strokeStyle = '#6fc3ff'; c.lineWidth = 2; c.beginPath();
    for (let x = 0; x <= W; x += 6) { const wx = cam + (x - W * 0.35) / PX; (x ? c.lineTo : c.moveTo).call(c, x, sy(this.ground(wx))); }
    c.stroke();
    c.font = '11px "IBM Plex Mono", monospace'; c.fillStyle = 'rgba(220,235,255,.55)'; c.textAlign = 'center';
    for (let m = Math.ceil(cam - 4); m < cam + 6; m++) if (m % 5 === 0 && m >= 0) { // distance posts
      const x = sx(m), y = sy(this.ground(m));
      c.fillRect(x - 1, y - 22, 2, 22); c.fillText(m + ' m', x, y - 26);
    }
    if (END < cam + 6) { const x = sx(END), y = sy(this.ground(END)); c.fillStyle = '#ffcf70'; c.fillRect(x - 2, y - 60, 4, 60); c.fillText('finish', x, y - 64); }
    c.textAlign = 'left';
    this.drawRobot(c, o.color, sx, sy);
    c.font = '600 15px "Chakra Petch", sans-serif'; c.fillStyle = '#eaf4ff';
    c.fillText(`${Math.max(0, this.p[1].x - this.startX).toFixed(1)} m`, 12, 24);
    if (this.fell) { c.fillStyle = '#ff7aa2'; c.fillText('fell', 12, 44); }
  }
  drawRobot(c, k = 0, sx, sy) {
    const col = ['#f5a83c', '#6fc3ff', '#ff7aa2', '#5fe0a0', '#b48cff', '#e8ecf8'][k % 6], p = this.p, P = i => [sx(p[i].x), sy(p[i].y)];
    c.lineCap = 'round';
    const leg = (a, b, f, toe, shade) => { // far leg darker
      c.strokeStyle = shade; c.lineWidth = 9; c.beginPath(); c.moveTo(...P(a)); c.lineTo(...P(b)); c.lineTo(...P(f)); c.stroke();
      c.fillStyle = shade; c.beginPath(); c.arc(...P(b), 5, 0, 6.283); c.fill();
      c.lineWidth = 6; c.beginPath(); c.moveTo(...P(f)); c.lineTo(...P(toe)); c.stroke(); // foot
    };
    leg(1, 4, 5, 7, '#5d6890');
    const [tx, ty] = P(0), [hx, hy] = P(1), ang = Math.atan2(tx - hx, -(ty - hy));
    c.save(); c.translate((tx + hx) / 2, (ty + hy) / 2); c.rotate(ang); // torso capsule
    const len = Math.hypot(tx - hx, ty - hy);
    const body = c.createLinearGradient(-12, 0, 12, 0);
    body.addColorStop(0, '#9aa6c4'); body.addColorStop(0.5, '#e4ebfa'); body.addColorStop(1, '#7d89a8');
    c.fillStyle = body; c.beginPath(); c.roundRect(-13, -len / 2 - 8, 26, len + 14, 12); c.fill();
    c.fillStyle = col; c.fillRect(-13, 2, 26, 6); // coloured band: which robot is which
    c.fillStyle = '#0b1238'; c.beginPath(); c.roundRect(-8, -len / 2 - 2, 18, 9, 4); c.fill(); // visor
    c.fillStyle = col; c.fillRect(3, -len / 2 + 1, 4, 3);
    c.restore();
    leg(1, 2, 3, 6, '#c8d4f0');
    c.fillStyle = '#c8d4f0'; c.beginPath(); c.arc(hx, hy, 6, 0, 6.283); c.fill();
  }
}

export default {
  name: 'Walker',
  inputs: ['tilt', 'spin', 'speed x', 'speed y', 'height', 'L hip', 'L knee', 'R hip', 'R knee',
    'L hip spd', 'L knee spd', 'R hip spd', 'R knee spd', 'L foot', 'R foot', 'ground +1', 'ground +2'],
  outputs: ['L hip', 'L knee', 'R hip', 'R knee'],
  scoreName: 'metres',
  width: W, height: H,
  maxSteps: 1600,
  Game,
};
