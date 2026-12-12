# ES-HyperNEAT lite

**Live demo:** https://kii-rin.github.io/eshyperneat/

Evolves neural-network brains right in the browser. Pick the method per run. Under each one is the best brain it
grew on Lunar Lander in 2½ minutes, as the page draws it (blue links push up, pink push down, brighter = stronger):

- **NEAT** (default): the genome is the brain. Best for small control tasks like Flappy Bird.

  <img src="docs/brain-neat.png" width="440" alt="NEAT brain on Lunar Lander">

- **ES-HyperNEAT**: NEAT evolves a pattern (a CPPN), and a quadtree search over it decides where neurons go
  and how they link. Best when there are many inputs laid out in space (sensor arcs, grids, symmetric bodies).

  <img src="docs/brain-es.png" width="440" alt="ES-HyperNEAT brain on Lunar Lander">

- **PPO**: reinforcement learning. One actor-critic network (2 hidden layers) learns by trial and error, with
  hand-written backprop and Adam. Its log follows Stable-Baselines3.

  <img src="docs/brain-ppo.png" width="440" alt="PPO brain on Lunar Lander">

- **CMA-ES**: evolves the weights of a fixed network (4-8-8-1), learning which weights to change together.
  Strong on small networks; its log follows pycma.

  <img src="docs/brain-cma.png" width="440" alt="CMA-ES brain on Lunar Lander">

- **SNAP** (ours): Self-tuning NEAT with Adaptive Pruning. Networks start as reflexes and grow or shrink, with no
  crossover. Each brain carries its own mutation step size; children of top brains change little, weak or stuck
  lineages explore more; a safe-mutation check shrinks any change that would make a child act too differently from
  its parent; an energy cost per neuron, link, cross-half link and path step keeps brains small; hidden neurons live
  in two halves with a mirror mutation (gene duplication); brains compete only with neighbours on a ring.
  On Flappy Bird (same 8,000 brain tests each) its average was ~420-490 vs ~270-325 for NEAT and ~400-435 for CMA-ES,
  with 2-4 link brains.

  <img src="docs/brain-snap.png" width="440" alt="SNAP brain on Lunar Lander">

- **ARS** (Augmented Random Search, Mania et al. 2018): tries 16 random directions for a linear brain, plays each
  forward and backward on the same level, and steps along the best 8. Inputs are normalised with running statistics.
  Very cheap per try, so it plays millions of frames in a minute. Fair test (90 s, 10 unseen levels, 2 runs):
  Flappy 515, Lunar Lander 228 (best with NEAT), Walker 159 (278/40, unstable), Car Racing 787.

  <img src="docs/brain-ars.png" width="440" alt="ARS brain on Lunar Lander">

- **SAC** (Soft Actor-Critic, Haarnoja et al. 2018): learns from a replay memory with two critics and automatic
  randomness. It learns the most per frame played, but each learning step is expensive in a browser, so in the 90 s
  test it is the weakest: Flappy 301, Lunar Lander 79, Walker -80, Car Racing 454. Give it much longer.

  <img src="docs/brain-sac.png" width="440" alt="SAC brain on Lunar Lander">

- **SNAP2** (ours + learning): SNAP evolution and a PPO learner share the time. Whichever is ahead on fresh unseen
  levels gets more of the time; when the learner is competitive its network is planted into the population as a SNAP
  brain (when it leads, into the weakest quarter of the population), so the average catches up and evolution can keep growing, pruning and mirroring it. The champion only changes when a newcomer beats it on
  two separate sets of unseen levels. The evolution part adds momentum (a lineage reuses the last weight change that
  worked) and racing (every brain plays one level, only the top 20% play all). SNAP is unchanged.
  Fair test (same 90 s each, then the champion plays 10 levels it never saw, average of 2-4 runs):

  | method | Flappy Bird | Lunar Lander | Walker | Car Racing |
  |---|---|---|---|---|
  | **SNAP2** | **515** | **219** | **245** | 835 |
  | NEAT | 515 | 213 | 126 | 817 |
  | PPO | 515 | 166 | 109 | **860** |
  | CMA-ES | 515 | 120 | 34 | 829 |
  | SNAP | 515 | 146 | 164 | 848 |

  SNAP2 wins Walker by far and Lunar Lander narrowly. On Car Racing most runs reach ~860-870 like PPO, but about one
  run in four ends near ~750, which pulls its average below PPO and SNAP.

  <img src="docs/brain-snap2.png" width="440" alt="SNAP2 brain on Lunar Lander">

- **All (compare)**: trains every method at once, each in its own thread, and plots their best score
  against training time. Each method's current best flies the same level in its own colour.

Each method has tested defaults; the Settings panel at the bottom lets you change them.
Your current session is cached automatically (every 15 s while training, on pause and when you leave), so reopening
the page picks up where you left off. Saves (each Save press makes a new snapshot, kept in your browser, up to 20) are separate;
download one to move it to another device.
Watch the champion play and its brain fire in real time. Plain JavaScript, no build step, no server.

GitHub Actions publishes the site to GitHub Pages on every push to `main`
(set Settings → Pages → Source to "GitHub Actions" once).

Run it locally with any static server:

    python -m http.server 8000      # open http://localhost:8000

## Files

- `eshyperneat.js`: NEAT, the quadtree substrate search for ES-HyperNEAT, settings for both, and the brain (`Net`).
- `snap.js`: SNAP, our own method (see above).
- `snap2.js`: SNAP2, built on SNAP.
- `cmaes.js`: CMA-ES (Hansen's standard settings, Jacobi eigen-decomposition).
- `ppo.js`: PPO (actor-critic network, GAE, clipped objective, Adam).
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
- **Drone Gates**: fly a two-rotor drone (side view) through 30 gates. Rotors only push along the drone's up, so
  moving sideways means tilting and losing lift. Gates get narrower and further apart in height; from gate 11 they
  slide up and down; wind grows along the course, with gust zones that hit hard. 12 inputs (speed, tilt, spin, height,
  next gap's distance/height/size/motion, the gap after it, wind), 2 outputs (left and right rotor). +1 per unit flown,
  +20 per gate, +100 for finishing; crashes -50 (best possible ~900). Fair test (90 s, 10 unseen courses, 2 runs):
  ARS 842, CMA-ES 766, NEAT 613, SNAP2 527, SNAP 480, PPO 307, SAC 25, ES-HyperNEAT -21.
- **Pixel Dodge**: no sensors, only pixels. The brain sees a 16 x 16 camera picture (256 inputs) riding on a ship
  that dodges falling rocks and catches coins (rock/wall 1, coin -1, ship 0.5, empty 0). 1 output (left/stay/right).
  +0.05 per frame alive, +5 per coin, -10 on a hit; rocks speed up and get wider. The camera is centred on the ship:
  with a fixed full-screen view no method learned anything in 5 minutes, because the same rock means left or right
  depending on where the ship is. The brain panel draws the 256 inputs as a live picture. CMA-ES switches to its
  diagonal form (sep-CMA-ES) for brains this big. Fair test (5 minutes, 10 unseen levels, 2 runs):
  SNAP2 46.6, ARS 37.2, SAC 21.9, PPO 12.3 (peaked at 113 but did not hold it), CMA-ES 9.7, NEAT 5.2, SNAP 0,
  ES-HyperNEAT -1.3.
- **Bird (3D)**: a pigeon-sized bird (0.35 kg, 75 cm wingspan) flies from food to food in 3D. Real-ish flight
  physics: a rigid body with gravity, drag and gusty 3D wind; each wing is three pieces and the tail one, and every
  piece gets lift and drag from the air it actually feels (the bird's speed and spin, the wing's own flapping, the
  wind), with stall past ~17 degrees and cambered wings. Nothing is scripted: the brain moves 7 joints (flap, twist and
  sweep of each wing, tail pitch) at muscle-like speed limits, and must discover flapping, staying level and turning
  by rolling. 23 inputs: what it feels in its own frame (velocity, spin, which way is up), height, direction and
  distance to the food, its joint angles, and a 6 Hz beat (like a spinal rhythm generator). +0.05 per frame in the
  air, +1 per metre closer, +20 per food (12 per course), small cost for flapping, -10 for hitting the ground.
  Drawn in simple 3D with a chase camera and a map. Hard and slow to learn; test (5 minutes, 10 unseen courses,
  1 run each): ARS 56, SNAP2 51, PPO 43 (peaked at 63), NEAT 36, SNAP 29, CMA-ES 25, SAC 24, ES-HyperNEAT 0.
  Most methods first learn to glide to the first food; flapping on to the next ones takes longer
  (ARS reached 4 foods after 2.5 minutes in the page).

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
