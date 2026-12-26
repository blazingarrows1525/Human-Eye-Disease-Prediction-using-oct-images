/**
 * Finds the faintest or smallest thing somebody can still make out, in as few questions as possible.
 *
 * It keeps a probability for every possible threshold and, after each answer, asks the question that is expected to
 * narrow those down the most. Levels are logarithmic, and a higher level is always easier to see.
 */

export interface Person {
  threshold: number;
  /** How quickly seeing turns into guessing, per log unit. */
  slope: number;
  /** The share of answers that go wrong by accident, however easy the question. */
  lapse: number;
}

interface Options {
  min: number;
  max: number;
  /** The hardest level the screen can show. */
  floor: number;
  choices: number;
  trials: number;
}

export interface Threshold {
  value: number;
  /** The truth lies between these with a probability of 95%. */
  low: number;
  high: number;
  /** Almost surely better than the screen can show, so the value is only a limit. */
  beyondScreen: boolean;
  /** Even the easiest level was mostly guesswork. */
  beyondRange: boolean;
}

export type Search = ReturnType<typeof startSearch>;

/** How certain it must be before saying that somebody sees better than the screen can show. */
const SURE = 0.8;

const STEP = 0.02;
const MARGIN = 0.3;
const SLOPES = [4, 7, 12];
const LAPSES = [0.01, 0.06];
/** An easy question now and then keeps people going, and shows whether they still understand the task. */
const EASY_EVERY = 8;
const EASIER = 0.35;

/** The chance of a right answer, from pure guessing far below the threshold to near certainty above it. */
export function chanceOfRight(level: number, { threshold, slope, lapse }: Person, choices: number): number {
  const guess = 1 / choices;
  return guess + (1 - guess - lapse) / (1 + Math.exp(-slope * (level - threshold)));
}

const range = (from: number, to: number) => Array.from({ length: Math.round((to - from) / STEP) + 1 }, (_, i) => from + i * STEP);

export function startSearch({ min, max, floor, choices, trials }: Options) {
  const hardest = Math.max(min, floor);
  const thresholds = range(min - MARGIN, max + MARGIN);
  const people = SLOPES.flatMap((slope) => LAPSES.flatMap((lapse) => thresholds.map((threshold) => ({ threshold, slope, lapse }))));
  const levels = range(hardest, max);
  const right = levels.map((level) => people.map((person) => chanceOfRight(level, person, choices)));
  let belief = people.map(() => 1 / people.length);
  let asked = 0;

  /** How far apart the thresholds still in play are expected to be after asking about this level. */
  function spreadAfter(chances: number[]): number {
    let [p, sum, squares, allSum, allSquares] = [0, 0, 0, 0, 0];
    for (let i = 0; i < people.length; i++) {
      const t = people[i].threshold;
      const weight = belief[i] * chances[i];
      p += weight;
      sum += weight * t;
      squares += weight * t * t;
      allSum += belief[i] * t;
      allSquares += belief[i] * t * t;
    }
    const q = 1 - p;
    return squares - (sum * sum) / p + (allSquares - squares) - (allSum - sum) ** 2 / q;
  }

  function next(): number {
    let best = 0;
    let least = Infinity;
    right.forEach((chances, i) => {
      const spread = spreadAfter(chances);
      if (spread < least) [best, least] = [i, spread];
    });
    return asked % EASY_EVERY === 0 ? Math.min(max, levels[best] + EASIER) : levels[best];
  }

  function answer(level: number, wasRight: boolean) {
    const updated = people.map((person, i) => {
      const chance = chanceOfRight(level, person, choices);
      return belief[i] * (wasRight ? chance : 1 - chance);
    });
    const total = updated.reduce((sum, p) => sum + p, 0);
    belief = updated.map((p) => p / total);
    asked++;
  }

  function result(): Threshold {
    const shares = thresholds.map((_, i) => {
      let share = 0;
      for (let k = i; k < belief.length; k += thresholds.length) share += belief[k];
      return share;
    });
    const at = (part: number) => {
      let sum = 0;
      return thresholds[shares.findIndex((share) => (sum += share) >= part)] ?? thresholds[thresholds.length - 1];
    };
    const value = thresholds.reduce((sum, t, i) => sum + t * shares[i], 0);
    return { value, low: at(0.025), high: at(0.975), beyondScreen: at(SURE) < hardest, beyondRange: value > max };
  }

  return { next, answer, result, done: () => asked >= trials, progress: () => asked / trials };
}
