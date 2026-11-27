// Headless training with Node, used by the GitHub Actions "Train" workflow (.github/workflows/train.yml).
// Writes a save in the same format as the page's saves, so the page can load it and replay the trained brains.
//
//   node train.mjs --game flappy-bird --method snap --minutes 20 [--resume saves/<file>.json] [--out out]
//   node train.mjs --index saves          (rebuilds saves/index.json, the list the page shows)
//   node train.mjs --publish out          (moves new saves into saves/, replacing the save each one continued from)
// --live <file>: also write a small live snapshot (progress + current best brains) every 2 minutes, for the page.
// Stopping (Ctrl-C, or Cancel on GitHub) saves first. To train on your own PC with the page, use server.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { Session, buildIndex, round } from './session.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith('--') ? [...a, [v.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : '']] : a), []));

if ('index' in args) { console.log(`index: ${buildIndex(args.index || 'saves').length} saves`); process.exit(0); }
if ('publish' in args) {
  const src = args.publish || 'out', names = [];
  fs.mkdirSync('saves', { recursive: true });
  for (const f of fs.existsSync(src) ? fs.readdirSync(src) : []) {
    if (!f.endsWith('.json')) continue;
    const sv = JSON.parse(fs.readFileSync(path.join(src, f), 'utf8'));
    if (sv.from && sv.from !== f && fs.existsSync(path.join('saves', path.basename(sv.from)))) fs.rmSync(path.join('saves', path.basename(sv.from)));
    fs.copyFileSync(path.join(src, f), path.join('saves', f)); names.push(f);
  }
  console.log(`index: ${buildIndex('saves').length} saves`);
  fs.writeFileSync(path.join(src, 'published.txt'), names.join(','));
  process.exit(0);
}

let resume = null;
if (args.resume) { // only files inside saves/
  const f = path.resolve('saves', path.basename(args.resume));
  if (!fs.existsSync(f)) { console.error('resume file not found in saves/:', args.resume); process.exit(1); }
  resume = JSON.parse(fs.readFileSync(f, 'utf8'));
}
let S;
try { S = new Session({ game: args.game, method: args.method, resume, resumeFile: args.resume ? path.basename(args.resume) : null }); }
catch (e) { console.error(e.message); process.exit(1); }
const minutes = Math.max(1, Math.min(340, +args.minutes || 20)), outDir = args.out || 'out', rows = [];
fs.mkdirSync(outDir, { recursive: true });
console.log(`${S.name} · ${minutes} min${resume ? ` · resuming ${args.resume} at ${S.unit} ${S.gen}` : ''}`);

const write = () => fs.writeFileSync(path.join(outDir, S.file), JSON.stringify(S.save(), round));
const live = running => { if (args.live) fs.writeFileSync(args.live, JSON.stringify(S.live(running), round)); };
let stopping = false;
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { // cancelled: keep the progress
  if (stopping) return;
  stopping = true;
  console.log(`stopping (${sig}): saving at ${S.unit} ${S.gen}`);
  write(); live(false); process.exit(0);
});
const t0 = Date.now(), end = t0 + minutes * 60000;
let lastSave = t0, lastPrint = 0, lastLive = 0;
while (Date.now() < end) {
  const res = await S.step();
  if (Date.now() - lastPrint > 30000) { // a progress line every 30 s
    lastPrint = Date.now();
    const m = ((Date.now() - t0) / 60000).toFixed(1);
    console.log(`${m.padStart(5)} min  ${S.unit} ${String(S.gen).padStart(5)}  best ${res.best.toFixed(1).padStart(7)}  avg ${res.mean.toFixed(1).padStart(7)}  ${S.env.scoreName || 'score'} ${res.score}`);
    rows.push([m, S.gen, res.best.toFixed(1), res.mean.toFixed(1), res.score]);
  }
  if (Date.now() - lastSave > 5 * 60000) { write(); lastSave = Date.now(); } // checkpoint, in case the job is stopped
  if (Date.now() - lastLive > 2 * 60000) { live(true); lastLive = Date.now(); }
  await new Promise(r => setImmediate(r)); // let a stop signal through
}
write(); live(false);
console.log(`done: ${S.unit} ${S.gen}, best ever ${S.bestFit.toFixed(1)}, average now ${S.hist.at(-1)[1].toFixed(1)} -> ${path.join(outDir, S.file)}`);
if (process.env.GITHUB_STEP_SUMMARY) { // a table on the run's page
  const pick = rows.filter((r, i) => i % Math.max(1, Math.ceil(rows.length / 15)) === 0 || i === rows.length - 1), sn = S.env.scoreName || 'score';
  fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### ${S.name}\n\nBest ever **${S.bestFit.toFixed(1)}**, average now **${S.hist.at(-1)[1].toFixed(1)}** after ${S.gen} ${S.unit}s (${minutes} min). Saved as \`saves/${S.file}\`.\n\n| min | ${S.unit} | best | average | ${sn} |\n|---|---|---|---|---|\n${pick.map(r => `| ${r.join(' | ')} |`).join('\n')}\n\n`);
}
