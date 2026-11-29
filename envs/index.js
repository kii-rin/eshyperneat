// Every environment the page offers. To add one: copy flappy-bird.js, change it, and add a line here.
//
// An environment file exports default { name, inputs, outputs, scoreName, width, height, maxSteps, Game }.
// Game: new Game(seed); reset() -> inputs array; step(outputs) -> { obs, reward, done };
//       score (a number shown in the stats); draw(ctx, { color }) paints one frame at width x height;
//       draw(ctx, { agentOnly: true, color }) paints only the player (used to show several winners at once).
//       color is 0..7 (1st..4th winner, or one per method in All mode). Games with the same seed must play the same level.
// Optional: maxFitness: the best possible score; when a population's average reaches it, a snapshot is saved.
// Optional: method: 'es' opens the game with ES-HyperNEAT (default is NEAT). Pick it for many inputs laid out in space.
// Keep inputs scaled to about -1..1. Outputs are in -1..1 (tanh).
import flappyBird from './flappy-bird.js';
import lunarLander from './lunar-lander.js';
import walker from './walker.js';
import carRacing from './car-racing.js';
import droneGates from './drone-gates.js';
import pixelDodge from './pixel-dodge.js';
import bird from './bird.js';

export default {
  'flappy-bird': flappyBird,
  'lunar-lander': lunarLander,
  'walker': walker,
  'car-racing': carRacing,
  'drone-gates': droneGates,
  'pixel-dodge': pixelDodge,
  bird,
};
