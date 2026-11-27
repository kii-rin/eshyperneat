// One training run in Node, shared by train.mjs (GitHub Actions) and server.mjs (your PC).
// Builds the method's trainer (new or from a save), steps it, and produces saves and live snapshots
// in the same formats the page uses.
import fs from 'node:fs';
import path from 'node:path';
import envs from './envs/index.js';
import { settingsFor, Neat, METHODS } from './eshyperneat.js';
import { generation, newNeat, playEpisode } from './worker.js';
import { PPO } from './ppo.js';
import { CMAES } from './cmaes.js';
import { SNAP } from './snap.js';
import { SNAP2 } from './snap2.js';

const SOLO = { ppo: PPO, cma: CMAES, snap: SNAP, snap2: SNAP2 };
export const round = (k, v) => (typeof v === 'number' && !Number.isInteger(v) ? +v.toPrecision(6) : v); // 6 digits is plenty

export class Session {
  /** game + method for a new run, or resume (a save object) with resumeFile (its file name, if any). where: label for the name. */
  constructor({ game, method, resume = null, resumeFile = null, where = 'GitHub' }) {
    if (resume) { game = resume.env; method = resume.P.method; }
    if (!envs[game]) throw new Error(`unknown game: ${game} (choose from ${Object.keys(envs).join(', ')})`);
    if (!METHODS[method]) throw new Error(`unknown method: ${method}`);
    this.game = game; this.method = method; this.env = envs[game]; this.resume = resume; this.resumeFile = resumeFile;
    const P = this.P = resume ? { ...settingsFor(method), ...resume.P } : settingsFor(method), env = this.env, st = resume && (resume.state || resume.neat);
    this.trainer = resume ? (SOLO[method] ? SOLO[method].fromJSON(st, P, env) : Neat.fromJSON(st, P)) : (SOLO[method] ? new SOLO[method](P, env) : newNeat(P, env));
    this.hist = resume ? resume.hist.slice() : [];
    this.bestFit = resume ? resume.bestFit ?? -Infinity : -Infinity; this.bestScore = resume ? resume.bestScore || 0 : 0;
    this.lineup = resume ? resume.lineup : null; this.gen = resume ? resume.gen : 0;
    this.t0 = Date.now(); this.trained = 0; // ms of training in this session (pauses excluded)
    this.id = (where === 'PC' ? 'pc-' : 'gh-') + this.t0; this.where = where;
    this.file = `${game}-${method}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}${where === 'PC' ? '-pc' : ''}.json`;
    this.unit = method === 'ppo' ? 'update' : 'gen';
    this.name = `${env.name} · ${METHODS[method].name}`;
  }
  /** One generation (or PPO update). */
  async step() {
    const t = Date.now(), T = this.trainer, res = SOLO[this.method] ? await T.next(null, playEpisode) : await generation(T, this.env, this.P);
    if (!SOLO[this.method]) T.epoch();
    this.gen = res.gen + 1; this.hist.push([res.best, res.mean]);
    this.bestFit = Math.max(this.bestFit, res.best); this.bestScore = Math.max(this.bestScore, res.score);
    this.lineup = { gen: res.gen, players: res.top }; this.last = res; this.trained += Date.now() - t;
    return res;
  }
  minutes() { return (this.resume?.minutes || 0) + this.trained / 60000; }
  /** A full save (can be resumed), in the page's format. */
  save() {
    return { id: this.id, run: this.resume ? this.resume.run || this.resume.id : this.id, from: this.resumeFile || undefined, env: this.game, P: this.P,
      state: this.trainer.toJSON(), date: Date.now(), minutes: +this.minutes().toFixed(1), name: `${this.name} · ${this.where}`,
      gen: this.gen, hist: this.hist, bestFit: this.bestFit, bestScore: this.bestScore, lineup: this.lineup };
  }
  /** A small snapshot for watching: progress and the current best brains. */
  live(running) {
    const h = this.hist, step = Math.max(1, Math.ceil(h.length / 300));
    return { game: this.game, method: this.method, name: this.name, running, updated: Date.now(), started: this.t0, minutes: this.minutes(),
      gen: this.gen, best: this.bestFit, avg: h.length ? h.at(-1)[1] : null, bestScore: this.bestScore, scoreName: this.env.scoreName,
      hist: h.filter((_, i) => i % step === 0 || i === h.length - 1), lineup: this.lineup, file: this.file };
  }
}

/** saves/index.json: the list of saves the page shows. */
export function buildIndex(dir = 'saves') {
  const list = [];
  for (const f of fs.existsSync(dir) ? fs.readdirSync(dir) : []) {
    if (!f.endsWith('.json') || f === 'index.json') continue;
    try {
      const sv = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')), h = sv.hist && sv.hist.at(-1);
      list.push({ file: f, name: sv.name, env: sv.env, method: sv.P.method, gen: sv.gen, best: sv.bestFit, avg: h ? h[1] : null, date: sv.date, minutes: sv.minutes });
    } catch (e) { console.warn('skipping', f, e.message); }
  }
  list.sort((a, b) => b.date - a.date);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'index.json'), JSON.stringify(list, round, 1));
  return list;
}
