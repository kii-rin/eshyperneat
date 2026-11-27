// One training job on your PC, in its own thread (server.mjs starts one per method, so All uses several cores).
import { parentPort, workerData } from 'node:worker_threads';
import { Session } from './session.mjs';

const S = new Session({ ...workerData, where: 'PC' });
let running = true, stop = false;
const post = () => parentPort.postMessage({ type: 'live', live: { ...S.live(running), paused: !running } });
parentPort.on('message', m => {
  if (m.cmd === 'pause') { running = false; post(); }
  if (m.cmd === 'resume') { running = true; post(); }
  if (m.cmd === 'stop') stop = true;
  if (m.cmd === 'save') parentPort.postMessage({ type: 'save', save: S.save(), ask: m.ask });
});
post();
let lastLive = Date.now(), lastSave = Date.now();
while (!stop) {
  if (!running) { // paused: stay idle, answer messages
    if (Date.now() - lastLive > 2000) { post(); lastLive = Date.now(); }
    await new Promise(r => setTimeout(r, 200));
    continue;
  }
  await S.step();
  if (Date.now() - lastLive > 1000) { post(); lastLive = Date.now(); }
  if (Date.now() - lastSave > 5 * 60000) { parentPort.postMessage({ type: 'checkpoint', save: S.save() }); lastSave = Date.now(); }
  await new Promise(r => setImmediate(r)); // let pause / stop / save messages through
}
running = false; post();
parentPort.postMessage({ type: 'final', save: S.save() });
