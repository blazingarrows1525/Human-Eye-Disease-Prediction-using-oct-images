import { chanceOfRight } from "./threshold.ts";

/**
 * Works out what glasses an eye needs from the distances at which it can still read small rings.
 *
 * A short-sighted eye sees sharply only up to a certain distance, and one divided by that distance in meters is the power
 * of the glasses it needs. Luo and others built an app on this (2022), and glasses chosen with it brought 200 eyes from
 * 20/74 to 20/21 on average (2026). Here every ring somebody answers, at any distance, narrows the estimate down.
 */

export interface Eyesight {
  /** In diopters. Below zero for short sight, the way opticians write it. */
  glasses: number;
  /** How far the eye can shift its focus nearer, in diopters. It fades with age. */
  focusing: number;
  /** The smallest ring it can read in perfect focus, in logMAR. */
  best: number;
  /** How fast it blurs out of focus, in arcminutes per diopter. That depends on the size of the pupil. */
  blur: number;
}

export interface Look {
  /** In millimeters. */
  distance: number;
  level: number;
  choices: number;
  right: boolean;
}

export interface Focus {
  glasses: number;
  /** The truth lies between these with a probability of 80%. */
  low: number;
  high: number;
  distance: "fine" | "short-sighted" | "unclear";
  /** Whether near things are blurry because the eye no longer focuses close enough. */
  reading: boolean;
}

/** The sides of a sheet of paper, as rulers everybody owns: its short side, its long side, and twice the long side. */
export const PAPER = { a4: [210, 297, 594], letter: [216, 279, 558] };

const SLOPE = 7;
const LAPSE = 0.03;
const ROUNDS = 24;
/** Where people hold a book or a phone, in diopters. */
const BOOK = 2.5;

const steps = (from: number, to: number, step: number) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);

/** The smallest ring this eye can read at this distance, in logMAR. */
function limitAt(distance: number, { glasses, focusing, best, blur }: Eyesight): number {
  const pull = 1000 / distance;
  const off = Math.max(-glasses - pull, pull + glasses - focusing, 0);
  return 0.5 * Math.log10(10 ** (2 * best) + (blur * off) ** 2);
}

export const chanceAt = (look: Omit<Look, "right">, eye: Eyesight) =>
  chanceOfRight(look.level, { threshold: limitAt(look.distance, eye), slope: SLOPE, lapse: LAPSE }, look.choices);

export function startFocus(looks: Look[] = []) {
  const eyes = steps(-9, 2, 0.25).flatMap((glasses) =>
    [0.25, 1, 2, 4, 8].flatMap((focusing) =>
      [-0.2, -0.1, 0, 0.1, 0.25, 0.5, 0.8].flatMap((best) => [1.8, 2.6, 3.6].map((blur) => ({ glasses, focusing, best, blur }))),
    ),
  );
  // Most people need weak glasses or none, and few eyes stay unsharp whatever the glasses.
  let belief = eyes.map(({ glasses, best }) => Math.exp(-Math.abs(glasses) / (glasses < 0 ? 5 : 0.8)) * Math.exp(-3 * Math.max(0, best)));
  let asked = 0;

  function learn(look: Look) {
    belief = belief.map((weight, i) => {
      const chance = chanceAt(look, eyes[i]);
      return weight * (look.right ? chance : 1 - chance);
    });
    const total = belief.reduce((sum, p) => sum + p, 0);
    belief = belief.map((p) => p / total);
  }
  looks.forEach(learn);

  /** Of these distances, the one where an answer is expected to teach the most, and how large the ring should be there. */
  function next(distances: number[], finest: (distance: number) => number): { distance: number; level: number } {
    let best = { distance: distances[0], level: finest(distances[0]) };
    let least = Infinity;
    const active = eyes.map((eye, i) => ({ eye, weight: belief[i] })).filter(({ weight }) => weight > 1e-5);
    for (const distance of distances) {
      const limits = active.map(({ eye }) => limitAt(distance, eye));
      for (const level of steps(Math.max(0, Math.ceil(10 * finest(distance)) / 10), 0.8, 0.1)) {
        let [p, sum, squares, all, allSum, allSquares] = [0, 0, 0, 0, 0, 0];
        active.forEach(({ eye, weight }, i) => {
          const right = weight * (0.125 + (0.875 - LAPSE) / (1 + Math.exp(-SLOPE * (level - limits[i]))));
          const g = eye.glasses;
          p += right;
          sum += right * g;
          squares += right * g * g;
          all += weight;
          allSum += weight * g;
          allSquares += weight * g * g;
        });
        const spread = squares - (sum * sum) / p + (allSquares - squares) - (allSum - sum) ** 2 / (all - p);
        if (spread < least) [best, least] = [{ distance, level }, spread];
      }
    }
    return best;
  }

  function chanceThat(holds: (eye: Eyesight) => boolean) {
    return eyes.reduce((sum, eye, i) => (holds(eye) ? sum + belief[i] : sum), 0);
  }

  function result(): Focus {
    const powers = [...new Set(eyes.map(({ glasses }) => glasses))];
    const at = (part: number) => powers.find((power) => chanceThat(({ glasses }) => glasses <= power) >= part) ?? powers[powers.length - 1];
    // Weaker glasses than this hardly change what somebody can read across a room.
    const short = chanceThat(({ glasses }) => glasses <= -0.75);
    return {
      glasses: eyes.reduce((sum, { glasses }, i) => sum + glasses * belief[i], 0),
      low: at(0.1),
      high: at(0.9),
      distance: short > 0.8 ? "short-sighted" : short < 0.3 ? "fine" : "unclear",
      reading: chanceThat(({ glasses, focusing }) => BOOK + glasses - focusing > 0.5) > 0.7,
    };
  }

  return {
    next,
    answer(look: Look) {
      learn(look);
      asked++;
    },
    done: () => asked >= ROUNDS,
    progress: () => asked / ROUNDS,
    result,
  };
}
