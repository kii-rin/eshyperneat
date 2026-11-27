// Every environment the page offers. To add one: copy flappy-bird.js, change it, and add a line here.
//
// An environment file exports default { name, inputs, outputs, scoreName, width, height, maxSteps, Game }.
// Game: new Game(seed); reset() -> inputs array; step(outputs) -> { obs, reward, done };
//       score (a number shown in the stats); draw(ctx) paints one frame at width x height.
// Keep inputs scaled to about -1..1. Outputs are in -1..1 (tanh).
import flappyBird from './flappy-bird.js';

export default {
  'flappy-bird': flappyBird,
};
