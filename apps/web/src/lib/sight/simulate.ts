import { chanceOfRight, type Person, type Search, type Threshold } from "./threshold.ts";

/** Puts a made-up person, whose sight is known exactly, through a whole test. */
export function examine(search: Search, person: Person, choices: number, roll: () => number): Threshold {
  while (!search.done()) {
    const level = search.next();
    search.answer(level, roll() < chanceOfRight(level, person, choices));
  }
  return search.result();
}

/** People differ in how sharply seeing turns into guessing, and everybody presses a wrong key now and then. */
export const somebody = (threshold: number, roll: () => number): Person => ({ threshold, slope: 4 + 8 * roll(), lapse: 0.04 * roll() });

/** Repeatable randomness, so that the same people come back every time. */
export function dice(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
