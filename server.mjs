// Train on your PC (all its cores) and control it from the page, on the PC or on your phone over Wi-Fi.
//
//   node server.mjs                 then open http://localhost:8765 (the phone uses the Wi-Fi address it prints)
//   node server.mjs --port 9000 --host 127.0.0.1      (127.0.0.1 = only this PC can open it)
//
// The page shows a "This PC" section: start the current game and method (or All) here, pause, resume, stop, watch live.
// Saves go to saves/ (every 5 minutes and when stopped) and appear under Finished rounds. Ctrl-C saves everything first.
// No packages needed: Node 18 or newer.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { buildIndex, round } from './session.mjs';
import envs from './envs/index.js';
import { METHODS } from './eshyperneat.js';

const root = path.dirname(fileURLToPath(import.meta.url)), savesDir = path.join(root, 'saves');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const PORT = +arg('port', 8765), HOST = arg('host', '0.0.0.0');
const ALL = ['neat', 'es', 'ppo', 'cma', 'snap', 'snap2'];
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.md': 'text/plain; charset=utf-8' };
const jobs = new Map();
let nextId = 1;

function writeSave(job, sv) { // replace this job's previous save (and the save it continued from)
  fs.mkdirSync(savesDir, { recursive: true });
  for (const old of [job.file, sv.from]) if (old && old !== job.newFile && fs.existsSync(path.join(savesDir, path.basename(old)))) fs.rmSync(path.join(savesDir, path.basename(old)));
  job.newFile = job.newFile || job.live?.file || `${sv.env}-${sv.P.method}-${Date.now()}-pc.json`;
  fs.writeFileSync(path.join(savesDir, job.newFile), JSON.stringify(sv, round));
  job.file = job.newFile; job.savedAt = Date.now();
  buildIndex(savesDir);
}
function start(opts) {
  const id = nextId++, worker = new Worker(new URL('./server-worker.mjs', import.meta.url), { workerData: opts });
  const job = { id, worker, live: null, done: false, error: null, asks: new Map(), file: opts.resumeFile || null };
  worker.on('message', m => {
    if (m.type === 'live') job.live = m.live;
    if (m.type === 'checkpoint' || m.type === 'final') writeSave(job, m.save);
    if (m.type === 'final') { job.done = true; worker.terminate(); }
    if (m.type === 'save' && job.asks.has(m.ask)) { job.asks.get(m.ask)(m.save); job.asks.delete(m.ask); }
  });
  worker.on('error', e => { job.error = String(e.message || e); job.done = true; console.error('job', id, e); });
  jobs.set(id, job);
  return id;
}
const summary = j => ({ id: j.id, done: j.done, error: j.error, savedAt: j.savedAt || null, file: j.file,
  ...(j.live ? (({ hist, lineup, ...rest }) => rest)(j.live) : {}) });
const pick = id => (id ? [jobs.get(+id)].filter(Boolean) : [...jobs.values()]).filter(j => !j.done);

async function api(req, res, url) {
  const send = (code, obj) => { res.writeHead(code, { 'content-type': 'application/json', 'cache-control': 'no-store' }); res.end(JSON.stringify(obj, round)); };
  let body = {};
  if (req.method === 'POST') {
    const chunks = [];
    let size = 0;
    for await (const c of req) { size += c.length; if (size > 64e6) return send(413, { error: 'too big' }); chunks.push(c); }
    try { body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : {}; } catch (e) { return send(400, { error: 'bad json' }); }
  }
  const p = url.pathname;
  if (p === '/api/status') return send(200, { pc: os.hostname(), cores: os.cpus().length, jobs: [...jobs.values()].map(summary) });
  if (p.startsWith('/api/live/')) { const j = jobs.get(+p.split('/')[3]); return j && j.live ? send(200, j.live) : send(404, { error: 'no such job' }); }
  if (p === '/api/start' && req.method === 'POST') {
    try {
      let resume = body.save || null, resumeFile = null;
      if (body.resumeFile) { resumeFile = path.basename(body.resumeFile); resume = JSON.parse(fs.readFileSync(path.join(savesDir, resumeFile), 'utf8')); }
      if (resume) return send(200, { ids: [start({ resume, resumeFile })] });
      if (!envs[body.game]) return send(400, { error: 'unknown game' });
      const methods = body.method === 'all' ? ALL : [body.method];
      if (!methods.every(m => METHODS[m])) return send(400, { error: 'unknown method' });
      return send(200, { ids: methods.map(method => start({ game: body.game, method })) });
    } catch (e) { return send(400, { error: String(e.message || e) }); }
  }
  if (['/api/pause', '/api/resume', '/api/stop'].includes(p) && req.method === 'POST') {
    const cmd = p.split('/')[2];
    for (const j of pick(body.id)) j.worker.postMessage({ cmd });
    return send(200, { ok: true });
  }
  if (p === '/api/clear' && req.method === 'POST') { for (const [id, j] of jobs) if (j.done) jobs.delete(id); return send(200, { ok: true }); }
  if (p.startsWith('/api/save/')) { // a full save of a running job (for Keep)
    const j = jobs.get(+p.split('/')[3]);
    if (!j || j.done) return send(404, { error: 'no such job' });
    const ask = Math.random();
    const sv = await new Promise(r => { j.asks.set(ask, r); j.worker.postMessage({ cmd: 'save', ask }); setTimeout(() => r(null), 30000); });
    return sv ? send(200, sv) : send(504, { error: 'timeout' });
  }
  send(404, { error: 'unknown' });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  if (url.pathname.startsWith('/api/')) return api(req, res, url).catch(e => { res.writeHead(500); res.end(String(e)); });
  let f = path.normalize(path.join(root, decodeURIComponent(url.pathname)));
  if (!f.startsWith(root) || f.includes(`${path.sep}.git`)) { res.writeHead(403); return res.end(); }
  if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, 'index.html');
  fs.readFile(f, (err, data) => {
    if (err) { res.writeHead(404); return res.end('not found'); }
    res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' });
    res.end(data);
  });
});
server.listen(PORT, HOST, () => {
  console.log(`Trainer running. Open http://localhost:${PORT}`);
  if (HOST === '0.0.0.0') for (const list of Object.values(os.networkInterfaces())) for (const a of list || [])
    if (a.family === 'IPv4' && !a.internal) console.log(`  on your phone (same Wi-Fi): http://${a.address}:${PORT}`);
  console.log(`  ${os.cpus().length} cores. Ctrl-C saves every job and stops.`);
});
let quitting = false;
process.on('SIGINT', async () => { // save everything first
  if (quitting) process.exit(0);
  quitting = true;
  const live = [...jobs.values()].filter(j => !j.done);
  console.log(live.length ? `saving ${live.length} job(s)...` : 'bye');
  for (const j of live) j.worker.postMessage({ cmd: 'stop' });
  const t = Date.now();
  while (live.some(j => !j.done) && Date.now() - t < 30000) await new Promise(r => setTimeout(r, 200));
  process.exit(0);
});
