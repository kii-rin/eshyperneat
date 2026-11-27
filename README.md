# ES-HyperNEAT lite

Evolves neural-network brains right in the browser with ES-HyperNEAT: NEAT evolves a pattern (a CPPN),
and a quadtree search over that pattern decides where neurons go and how they link.
Watch the champion play and its brain fire in real time. Plain JavaScript, no build step, no server.

GitHub Actions publishes the site to GitHub Pages on every push to `main`
(set Settings → Pages → Source to "GitHub Actions" once).

Run it locally with any static server:

    python -m http.server 8000      # open http://localhost:8000

## Files

- `eshyperneat.js`: NEAT over CPPNs, the quadtree substrate search, and the brain (`Net`).
- `worker.js`: runs evolution in a Web Worker so the page stays smooth. Levels (pipe layouts) change every `newLevelsEvery` generations.
- `index.html`: the page: champion replay, live brain, stats, fitness curve.
- `envs/`: one file per game. `envs/index.js` lists them.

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
  Game,                       // class: constructor(seed), reset() -> inputs, step(outputs) -> { obs, reward, done },
};                            //        .score, .t (steps so far), draw(ctx)
```
