# ES-HyperNEAT lite

Evolves neural-network brains right in the browser. Pick the method per run:

- **NEAT** (default): the genome is the brain. Best for small control tasks like Flappy Bird.
- **ES-HyperNEAT**: NEAT evolves a pattern (a CPPN), and a quadtree search over it decides where neurons go
  and how they link. Best when there are many inputs laid out in space (sensor arcs, grids, symmetric bodies).
- **PPO**: reinforcement learning. One actor-critic network (2 hidden layers) learns by trial and error, with
  hand-written backprop and Adam. Its log follows Stable-Baselines3.
- **CMA-ES**: evolves the weights of a fixed network (4-8-8-1), learning which weights to change together.
  Strong on small networks; its log follows pycma.
- **SNAP** (ours): Self-tuning NEAT with Adaptive Pruning. Networks start as reflexes and grow or shrink, with no
  crossover. Each brain carries its own mutation step size; children of top brains change little, weak or stuck
  lineages explore more; a safe-mutation check shrinks any change that would make a child act too differently from
  its parent; an energy cost per neuron, link, cross-half link and path step keeps brains small; hidden neurons live
  in two halves with a mirror mutation (gene duplication); brains compete only with neighbours on a ring.
  On Flappy Bird (same 8,000 brain tests each) its average was ~420-490 vs ~270-325 for NEAT and ~400-435 for CMA-ES,
  with 2-4 link brains.
- **SNAP2** (ours + learning): SNAP plus momentum (a lineage reuses the last weight change that worked), racing (every
  brain plays one level, only the top 20% play all) and lifetime learning: each generation the top 2 brains get a short
  PPO session on their own weights (2,048 frames, 5 rounds of clipped updates with Adam, a critic shared by the whole
  population, exploration noise each brain learns); children inherit the learned weights. SNAP is unchanged.
  On Walker it reaches bests of ~220 but its average (~50-130) stays below PPO's (~180-230): PPO spends all its time
  learning from frames, while evolution spends most of it testing many brains. A population where every brain is a
  PPO learner (population-based training) needs several times PPO's training time to catch up.
- **All (compare)**: trains every method at once, each in its own thread, and plots their best score
  against training time. Each method's current best flies the same level in its own colour.

Each method has tested defaults; the Settings panel at the bottom lets you change them.
Your current session is cached automatically (every 15 s while training, on pause and when you leave), so reopening
the page picks up where you left off. Saves (each Save press makes a new snapshot, kept in your browser, up to 20) are separate;
download one to move it to another device.
Watch the champion play and its brain fire in real time. Plain JavaScript, no build step, no server.

GitHub Actions publishes the site to GitHub Pages on every push to `main`
(set Settings → Pages → Source to "GitHub Actions" once).

## Train on GitHub (no battery needed)

Actions tab -> **Train** -> Run workflow: pick a game, a method (or `all`) and minutes per round (up to 340).
With **keep running** (on by default) each round starts the next one from where it stopped, until you press
**Cancel** on the run; cancelling saves first. While it trains, progress and the current best brains are pushed to
the `live` branch every 5 minutes. On the page, **On GitHub** shows whether it is training, each method's live
progress (**Watch** plays GitHub's current best brains here; nothing trains on the phone), and finished rounds
(**Load** to continue in the browser, **Keep** to copy to your device). Each round's save replaces the one it
continued from, so `saves/` holds the latest of each run. To continue an old save, put its file name in `resume`.

    node train.mjs --game car-racing --method snap --minutes 20     # the same thing on any computer with Node

## Train on your PC (fastest)

    node server.mjs          # Node 18+, no packages; then open http://localhost:8765

The page gets a **This PC** section: **Train on PC** starts the selected game and method (or all methods, one CPU core
each), and each job can be watched live, paused, resumed, stopped or kept. Jobs save to `saves/` every 5 minutes and
when stopped (they then show under Finished rounds); Ctrl-C in the terminal saves everything first. To control it from
your phone, open the Wi-Fi address the server prints (`--host 127.0.0.1` keeps it to this PC only).

Run it locally with any static server:

    python -m http.server 8000      # open http://localhost:8000

## Files

- `eshyperneat.js`: NEAT, the quadtree substrate search for ES-HyperNEAT, settings for both, and the brain (`Net`).
- `snap.js`: SNAP, our own method (see above).
- `snap2.js`: SNAP2, built on SNAP.
- `cmaes.js`: CMA-ES (Hansen's standard settings, Jacobi eigen-decomposition).
- `ppo.js`: PPO (actor-critic network, GAE, clipped objective, Adam).
- `train.mjs`: headless training for GitHub Actions (`.github/workflows/train.yml`) or any computer with Node.
- `session.mjs`: one training run in Node (shared by train.mjs and the PC server).
- `server.mjs`, `server-worker.mjs`: the PC server; one worker thread per training job.
- `tools/push-live.sh`: pushes live snapshots to the `live` branch during GitHub training.
- `worker.js`: runs training in a Web Worker so the page stays smooth. Levels (pipe layouts) change every `newLevelsEvery` generations.
- `index.html`: the page: champion replay, live brain, stats, fitness curve.
- `envs/`: one file per game. `envs/index.js` lists them.

## Games

- **Flappy Bird**: 4 inputs, 1 output (flap). A perfect run scores 515.
- **Lunar Lander**: 8 inputs (position, speed, tilt, spin, leg contacts), 2 outputs (main and side engines). Own physics,
  scored like Gymnasium's LunarLanderContinuous: ~200 means solved.
- **Walker**: a two-legged robot walking over bumpy ground. 17 inputs (torso tilt/spin, hip speed/height, joint
  angles and speeds, foot contacts, ground ahead), 4 outputs (target angle for each hip and knee). Own simple physics:
  the pose is built from the support foot, the body is an inverted pendulum on the support ankle, and a landing swing
  foot becomes the new support. Scored like Gymnasium's BipedalWalker (~300 at the finish). The hardest game here:
  in tests PPO learned to walk best, then SNAP and NEAT.
- **Car Racing**: laps around a random loop track (new track every few generations). 11 inputs (9 distance sensors
  fanned from far left to far right, speed, heading relative to the track), 2 outputs (steer, throttle/brake). Sideways
  grip is limited, so hairpins need braking. 100 points per lap. Made to test SNAP: the sensors mirror left and right.
  In tests (8,000 brain tests or ~150 s): CMA-ES ~660-700 average, PPO ~725, NEAT ~610-640, SNAP ~515-710 with
  23-26 link brains, SNAP2 ~445-625, ES-HyperNEAT ~35-60.

## Add a game

Copy `envs/flappy-bird.js`, change it, and add one line to `envs/index.js`. A game file exports:

```js
export default {
  name: 'My Game',
  inputs: ['a', 'b'],         // labels for the brain view; keep values about -1..1
  outputs: ['left', 'right'], // brain outputs are -1..1 (tanh)
  scoreName: 'points',        // shown as "Best points"
  width: 500, height: 360,    // drawing size
  maxSteps: 3000,
  method: 'es',               // optional: open this game with ES-HyperNEAT (default NEAT)
  Game,                       // class: constructor(seed), reset() -> inputs, step(outputs) -> { obs, reward, done },
};                            //        .score, .t (steps so far), draw(ctx)
```
