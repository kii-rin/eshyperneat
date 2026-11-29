// Runs evolution in the background so the page stays smooth.
import { Neat, makeNet, settingsFor } from './eshyperneat.js';
import { PPO } from './ppo.js';
import { CMAES } from './cmaes.js';
import { SNAP } from './snap.js';
import { SNAP2 } from './snap2.js';
import { ARS } from './ars.js';
import { SAC } from './sac.js';

const SOLO = { ppo: PPO, cma: CMAES, snap: SNAP, snap2: SNAP2, ars: ARS, sac: SAC }; // trainers with their own next() step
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

/** Scores every genome on the same seeds; returns this generation's summary with its top 4 brains. */
export async function generation(neat, env, P, onProgress) {
  const base = Math.floor(neat.gen / P.newLevelsEvery); // same levels for a while, so lucky runs don't decide who breeds
  const seeds = Array.from({ length: P.episodes }, (_, k) => base * 1000 + k + 1), rows = [];
  for (let i = 0; i < neat.pop.length; i++) {
    const g = neat.pop[i], net = makeNet(g, env.inputs.length, env.outputs.length, P);
    let fit = 0, score = 0;
    for (const s of seeds) { const game = new env.Game(s); fit += playEpisode(game, net, env.maxSteps); score = Math.max(score, game.score); }
    g.fit = fit / seeds.length;
    rows.push({ g, net, score });
    if (onProgress && i % 10 === 9) await onProgress((i + 1) / neat.pop.length);
  }
  rows.sort((a, b) => b.g.fit - a.g.fit);
  const fits = rows.map(r => r.g.fit), mean = fits.reduce((t, f) => t + f, 0) / fits.length;
  const sd = Math.sqrt(fits.reduce((t, f) => t + (f - mean) ** 2, 0) / fits.length);
  const ds = []; // genetic distance between every pair of CPPNs
  for (let i = 0; i < neat.pop.length; i++) for (let j = i + 1; j < neat.pop.length; j++) ds.push(Neat.dist(neat.pop[i], neat.pop[j]));
  const dm = ds.reduce((t, d) => t + d, 0) / (ds.length || 1), dsd = Math.sqrt(ds.reduce((t, d) => t + (d - dm) ** 2, 0) / (ds.length || 1));
  return { gen: neat.gen, pop: rows.length, best: fits[0], mean, sd, dist: [dm, dsd], score: Math.max(...rows.map(r => r.score)),
    top: distinct(rows).map(r => ({ net: r.net.data(), fit: r.g.fit, cppn: [r.g.nodes.length, r.g.conns.filter(c => c[3]).length] })) };
}

function distinct(rows) { // the top 4 different brains (copies of the best would fly as one bird)
  const out = [], seen = new Set();
  for (const r of rows) {
    const key = r.g.fit + '|' + r.net.edges.map(e => e[2].toFixed(4)).join();
    if (!seen.has(key)) { seen.add(key); out.push(r); }
    if (out.length === 4) break;
  }
  return out;
}

/** NEAT evolves the brain directly (game inputs + bias -> outputs); ES-HyperNEAT evolves a 6-input CPPN. */
export const newNeat = (P, env) => (P.method === 'neat' ? new Neat(P, env.inputs.length + 1, env.outputs.length) : new Neat(P));

const tick = () => new Promise(r => setTimeout(r, 0));

async function loop() {
  if (busy) return;
  busy = true;
  while (running) {
    const t0 = performance.now(), n = neat, progress = async f => { postMessage({ type: 'progress', f }); await tick(); };
    if (Object.values(SOLO).some(C => n instanceof C)) { // one update / generation per report
      const res = await n.next(progress, playEpisode);
      if (n === neat) postMessage({ type: 'gen', ...res, time: (performance.now() - t0) / 1000 });
    } else {
      const res = await generation(n, env, P, progress);
      if (n !== neat) continue; // reset while this generation ran
      n.epoch();
      postMessage({ type: 'gen', ...res, species: n.info, extinct: n.extinct, time: (performance.now() - t0) / 1000 });
    }
    await tick();
  }
  busy = false;
}

if (typeof self !== 'undefined' && typeof WorkerGlobalScope !== 'undefined') {
  self.onmessage = e => {
    const m = e.data;
    if (m.cmd === 'reset') { running = false; env = envs[m.env]; P = { ...settingsFor(m.P.method), ...m.P }; neat = SOLO[P.method] ? new SOLO[P.method](P, env) : newNeat(P, env); }
    if (m.cmd === 'load') { running = false; env = envs[m.save.env]; P = { ...settingsFor(m.save.P.method), ...m.save.P }; const d = m.save.state || m.save.neat;
      neat = SOLO[P.method] ? SOLO[P.method].fromJSON(d, P, env) : Neat.fromJSON(d, P); }
    if (m.cmd === 'save') postMessage({ type: 'state', state: neat.toJSON(), P, auto: m.auto });
    if (m.cmd === 'start') { running = true; loop(); }
    if (m.cmd === 'pause') running = false;
  };
}
