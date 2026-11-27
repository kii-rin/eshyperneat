// Headless training with Node, used by the GitHub Actions "Train" workflow (.github/workflows/train.yml).
// Writes a save in the same format as the page's saves, so the page can load it and replay the trained brains.
//
//   node train.mjs --game flappy-bird --method snap --minutes 20 [--resume saves/<file>.json] [--out out]
//   node train.mjs --index saves          (rebuilds saves/index.json, the list the page shows)
// --live <file>: also write a small live snapshot (progress + current best brains) every 2 minutes, for the page.
// Stopping (Ctrl-C, or Cancel on GitHub) saves first.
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
const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith('--') ? [...a, [v.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : '']] : a), []));
const round = (k, v) => (typeof v === 'number' && !Number.isInteger(v) ? +v.toPrecision(6) : v);

function buildIndex(dir) {
  const list = [];
  for (const f of fs.existsSync(dir) ? fs.readdirSync(dir) : []) {
    if (!f.endsWith('.json') || f === 'index.json') continue;
    try {
      const sv = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')), h = sv.hist && sv.hist.at(-1);
      list.push({ file: f, name: sv.name, env: sv.env, method: sv.P.method, gen: sv.gen, best: sv.bestFit, avg: h ? h[1] : null, date: sv.date, minutes: sv.minutes });
    } catch (e) { console.warn('skipping', f, e.message); }
  }
  list.sort((a, b) => b.date - a.date);
  fs.writeFileSync(path.join(dir, 'index.json'), JSON.stringify(list, round, 1));
  console.log(`index: ${list.length} saves`);
}
if ('index' in args) { buildIndex(args.index || 'saves'); process.exit(0); }
if ('publish' in args) { // --publish <dir>: move new saves into saves/, replacing the save each one continued from
  const src = args.publish || 'out', names = [];
  fs.mkdirSync('saves', { recursive: true });
  for (const f of fs.existsSync(src) ? fs.readdirSync(src) : []) {
    if (!f.endsWith('.json')) continue;
    const sv = JSON.parse(fs.readFileSync(path.join(src, f), 'utf8'));
    if (sv.from && sv.from !== f && fs.existsSync(path.join('saves', path.basename(sv.from)))) fs.rmSync(path.join('saves', path.basename(sv.from)));
    fs.copyFileSync(path.join(src, f), path.join('saves', f)); names.push(f);
  }
  buildIndex('saves');
  fs.writeFileSync(path.join(src, 'published.txt'), names.join(','));
  process.exit(0);
}

let resume = null;
if (args.resume) { // only files inside saves/
  const f = path.resolve('saves', path.basename(args.resume));
  if (!fs.existsSync(f)) { console.error('resume file not found in saves/:', args.resume); process.exit(1); }
  resume = JSON.parse(fs.readFileSync(f, 'utf8'));
}
const game = resume ? resume.env : args.game, method = resume ? resume.P.method : args.method;
if (!envs[game]) { console.error('unknown game:', game, '- choose from', Object.keys(envs).join(', ')); process.exit(1); }
if (!METHODS[method]) { console.error('unknown method:', method); process.exit(1); }
const env = envs[game], minutes = Math.max(1, Math.min(340, +args.minutes || 20)), P = resume ? { ...settingsFor(method), ...resume.P } : settingsFor(method);
const trainer = resume ? (SOLO[method] ? SOLO[method].fromJSON(resume.state || resume.neat, P, env) : Neat.fromJSON(resume.state || resume.neat, P))
  : (SOLO[method] ? new SOLO[method](P, env) : newNeat(P, env));
const hist = resume ? resume.hist.slice() : [];
let bestFit = resume ? resume.bestFit ?? -Infinity : -Infinity, bestScore = resume ? resume.bestScore || 0 : 0, lineup = resume ? resume.lineup : null, gen = resume ? resume.gen : 0;
const t0 = Date.now(), id = 'gh-' + t0, outDir = args.out || 'out', file = `${game}-${method}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.json`;
fs.mkdirSync(outDir, { recursive: true });
const unit = method === 'ppo' ? 'update' : 'gen', rows = [];
console.log(`${env.name} · ${METHODS[method].name} · ${minutes} min${resume ? ` · resuming ${args.resume} at ${unit} ${gen}` : ''}`);

function live(running) { // small: progress and the current best brains, for watching (not for resuming)
  if (!args.live) return;
  const step = Math.max(1, Math.ceil(hist.length / 300)), h = hist.filter((_, i) => i % step === 0 || i === hist.length - 1);
  fs.writeFileSync(args.live, JSON.stringify({ game, method, name: `${env.name} · ${METHODS[method].name}`, running, updated: Date.now(),
    started: t0, minutes: (resume?.minutes || 0) + (Date.now() - t0) / 60000, gen, best: bestFit, avg: hist.length ? hist.at(-1)[1] : null,
    bestScore, scoreName: env.scoreName, hist: h, lineup, file }, round));
}
function write() {
  const sv = { id, run: resume ? resume.run || resume.id : id, from: resume ? path.basename(args.resume) : undefined, env: game, P, state: trainer.toJSON(), date: Date.now(), minutes: +((resume?.minutes || 0) + (Date.now() - t0) / 60000).toFixed(1), // time actually trained
    name: `${env.name} · ${METHODS[method].name} · GitHub`, gen, hist, bestFit, bestScore, lineup };
  fs.writeFileSync(path.join(outDir, file), JSON.stringify(sv, round));
}

let stopping = false;
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { // cancelled: keep the progress
  if (stopping) return;
  stopping = true;
  console.log(`stopping (${sig}): saving at ${unit} ${gen}`);
  write(); live(false); process.exit(0);
});
const end = t0 + minutes * 60000;
let lastSave = t0, lastPrint = 0, lastLive = 0;
while (Date.now() < end) {
  const res = SOLO[method] ? await trainer.next(null, playEpisode) : await generation(trainer, env, P);
  if (!SOLO[method]) trainer.epoch();
  gen = res.gen + 1; hist.push([res.best, res.mean]); bestFit = Math.max(bestFit, res.best); bestScore = Math.max(bestScore, res.score);
  lineup = { gen: res.gen, players: res.top };
  if (Date.now() - lastPrint > 30000) { // a progress line every 30 s
    lastPrint = Date.now();
    const line = `${((Date.now() - t0) / 60000).toFixed(1).padStart(5)} min  ${unit} ${String(gen).padStart(5)}  best ${res.best.toFixed(1).padStart(7)}  avg ${res.mean.toFixed(1).padStart(7)}  ${env.scoreName || 'score'} ${res.score}`;
    console.log(line); rows.push([((Date.now() - t0) / 60000).toFixed(1), gen, res.best.toFixed(1), res.mean.toFixed(1), res.score]);
  }
  if (Date.now() - lastSave > 5 * 60000) { write(); lastSave = Date.now(); } // checkpoint, in case the job is stopped
  if (Date.now() - lastLive > 2 * 60000) { live(true); lastLive = Date.now(); }
  await new Promise(r => setImmediate(r)); // let a stop signal through
}
write(); live(false);
console.log(`done: ${unit} ${gen}, best ever ${bestFit.toFixed(1)}, average now ${hist.at(-1)[1].toFixed(1)} -> ${path.join(outDir, file)}`);
if (process.env.GITHUB_STEP_SUMMARY) { // a table on the run's page
  const pick = rows.filter((r, i) => i % Math.max(1, Math.ceil(rows.length / 15)) === 0 || i === rows.length - 1);
  fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### ${env.name} · ${METHODS[method].name}\n\nBest ever **${bestFit.toFixed(1)}**, average now **${hist.at(-1)[1].toFixed(1)}** after ${gen} ${unit}s (${minutes} min). Saved as \`saves/${file}\`.\n\n| min | ${unit} | best | average | ${env.scoreName || 'score'} |\n|---|---|---|---|---|\n${pick.map(r => `| ${r.join(' | ')} |`).join('\n')}\n\n`);
}
