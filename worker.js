// Runs evolution in the background so the page stays smooth.
import { Neat, compileCppn, buildNet, DEFAULTS } from './eshyperneat.js';
import envs from './envs/index.js';

let neat = null, env = null, P = null, running = false, busy = false;

export function playEpisode(game, net, maxSteps) {
  net.reset();
  let obs = game.reset(), total = 0;
  for (let t = 0; t < maxSteps; t++) {
    const r = game.step(net.step(obs));
    total += r.reward; obs = r.obs;
    if (r.done) break;
  }
  return total;
}

/** Scores every genome on the same seeds; returns this generation's summary. */
export async function generation(neat, env, P, onProgress) {
  const seeds = Array.from({ length: P.episodes }, (_, k) => neat.gen * 1000 + k + 1);
  let best = null, bestNet = null, bestScore = 0, sum = 0;
  for (let i = 0; i < neat.pop.length; i++) {
    const g = neat.pop[i], net = buildNet(compileCppn(g), env.inputs.length, env.outputs.length, P);
    let fit = 0, score = 0;
    for (const s of seeds) { const game = new env.Game(s); fit += playEpisode(game, net, env.maxSteps); score = Math.max(score, game.score); }
    g.fit = fit / seeds.length; sum += g.fit;
    if (!best || g.fit > best.fit) { best = g; bestNet = net; bestScore = score; }
    if (onProgress && i % 10 === 9) await onProgress((i + 1) / neat.pop.length);
  }
  return { gen: neat.gen, best: best.fit, mean: sum / neat.pop.length, score: bestScore, net: bestNet.data() };
}

const tick = () => new Promise(r => setTimeout(r, 0));

async function loop() {
  if (busy) return;
  busy = true;
  while (running) {
    const n = neat, res = await generation(n, env, P, async f => { postMessage({ type: 'progress', f }); await tick(); });
    if (n !== neat) continue; // reset while this generation ran
    n.epoch();
    postMessage({ type: 'gen', ...res, species: neat.species.length });
    await tick();
  }
  busy = false;
}

if (typeof self !== 'undefined' && typeof WorkerGlobalScope !== 'undefined') {
  self.onmessage = e => {
    const m = e.data;
    if (m.cmd === 'reset') { running = false; env = envs[m.env]; P = { ...DEFAULTS, ...(m.P || {}) }; neat = new Neat(P); }
    if (m.cmd === 'start') { running = true; loop(); }
    if (m.cmd === 'pause') running = false;
  };
}
