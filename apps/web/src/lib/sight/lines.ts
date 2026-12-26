import { chanceAt, LAPSE, limitAt, loosen, MOST_PLUS, SLOPE, spreadAfter, STRONGEST, type Eyesight, type Focus, type Look, type Range } from "./focus.ts";

/**
 * Astigmatism blurs lines of one direction more than others. In a fan of equal lines, one then looks darker. The fan is
 * turned at random between rounds, so a real difference comes back in the same direction and a guess doesn't.
 *
 * Blur along a line does nothing to it, so lines in the sharp direction and lines across it each show the power of the eye
 * in one direction only. Measured one after the other, their difference is the strength of the astigmatism.
 */

/** The lines in the fan, spread over half a circle. */
export const SPOKES = 12;
export const ROUNDS = 3;
const SAME = 0.93;

export interface Fan {
  astigmatism: boolean;
  /** The direction that stays sharp, in degrees up from the horizontal, as the person sees it. */
  direction: number | null;
}

export interface LinesAnswer extends Fan {
  /** The strength in diopters, or nothing when no direction stood out. Below zero, as most opticians write it. */
  cylinder?: Range;
}

/** `picks` are the directions chosen in each round, in degrees, or null where all lines looked alike. */
export function judgeLines(picks: (number | null)[]): Fan {
  const chosen = picks.filter((pick) => pick !== null);
  if (chosen.length < ROUNDS) return { astigmatism: false, direction: null };
  // A line at 179 degrees is almost the one at 0, so average on a circle that goes around once in 180.
  const [x, y] = [Math.cos, Math.sin].map((part) => chosen.reduce((sum, pick) => sum + part((pick * Math.PI) / 90), 0) / chosen.length);
  if (Math.hypot(x, y) < SAME) return { astigmatism: false, direction: null };
  const direction = (Math.atan2(y, x) * 90) / Math.PI;
  return { astigmatism: true, direction: ((Math.round(direction / 15) * 15 + 180) % 180) };
}

/** Opticians face the person they test, so they count from the other side, and they write 180 for 0. */
export const axisOf = (direction: number) => ((90 - direction + 179) % 180) + 1;

/** Lines hide in one of four places, drawn so that they vanish into the gray around them once they blur. */
export const PLACES = 4;
const CYLINDER_ROUNDS = 28;

export interface LineLook extends Omit<Look, "choices" | "pinhole"> {
  /** Whether the lines run across the direction that stays sharp. */
  crossed: boolean;
}

export const chanceOfLines = (look: Omit<LineLook, "right">, eye: Eyesight) => chanceAt({ ...look, choices: PLACES }, eye);

const steps = (from: number, to: number, step: number) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);

/** Finds both powers of an eye whose rings have already told the one in the middle. */
export function startCylinder(known: Focus, lens = 0) {
  const spread = Math.hypot((known.high - known.low) / 2.56, 0.35);
  // Blurred lines vanish a little sooner than blurred rings, by about 0.37 arcminutes per diopter and millimeter of pupil.
  const eyes = steps(STRONGEST, MOST_PLUS, 0.25).flatMap((sphere) =>
    steps(-5, 0, 0.25).flatMap((cylinder) =>
      [-0.5, -0.3, -0.1, 0.1, 0.4].flatMap((best) => [0.8, 1.2, 1.7, 2.3].map((blur) => ({ sphere, cylinder, best, blur, focusing: known.focusing }))),
    ),
  );
  type Kind = (typeof eyes)[number];
  const seen = (eye: Kind, crossed: boolean): Eyesight => ({ ...eye, glasses: eye.sphere + (crossed ? eye.cylinder : 0) });
  let belief = eyes.map(({ sphere, cylinder }) => Math.exp(-(((sphere + cylinder / 2 - known.glasses) / spread) ** 2) / 2 + cylinder / 0.9));
  let asked = 0;

  function settle(weights: number[]) {
    const total = weights.reduce((sum, p) => sum + p, 0);
    belief = weights.map((p) => p / total);
  }
  settle(belief);

  function next(distances: number[], finest: (distance: number) => number): Omit<LineLook, "right"> {
    const active = eyes.filter((_, i) => belief[i] > 1e-5);
    const weights = belief.filter((weight) => weight > 1e-5);
    const values = active.map(({ cylinder }) => cylinder);
    let [found, least] = [{ distance: distances[0], lens, crossed: false, level: 0.5 }, Infinity];
    for (const distance of distances) {
      for (const crossed of [false, true]) {
        const limits = active.map((eye) => Math.exp(SLOPE * limitAt({ distance, lens }, seen(eye, crossed))));
        for (const level of steps(Math.max(-0.3, Math.ceil(10 * finest(distance)) / 10), 0.8, 0.1)) {
          const ease = Math.exp(-SLOPE * level);
          const left = spreadAfter(weights, values, (i) => 1 / PLACES + (1 - 1 / PLACES - LAPSE) / (1 + ease * limits[i]));
          if (left < least) [found, least] = [{ distance, lens, crossed, level }, left];
        }
      }
    }
    return found;
  }

  function range(of: (eye: Kind) => number): Range {
    const values = [...new Set(eyes.map(of))].sort((a, b) => a - b);
    const shares = new Map<number, number>();
    eyes.forEach((eye, i) => shares.set(of(eye), (shares.get(of(eye)) ?? 0) + belief[i]));
    const at = (part: number) => {
      let sum = 0;
      return values.find((value) => (sum += shares.get(value) ?? 0) >= part) ?? values[values.length - 1];
    };
    const value = eyes.reduce((sum, eye, i) => sum + of(eye) * belief[i], 0);
    return { value, low: loosen(value, Math.min(at(0.1), value - 0.01)), high: loosen(value, Math.max(at(0.9), value + 0.01)) };
  }

  return {
    next,
    answer(look: LineLook) {
      settle(eyes.map((eye, i) => (belief[i] ? belief[i] * (look.right ? chanceOfLines(look, seen(eye, look.crossed)) : 1 - chanceOfLines(look, seen(eye, look.crossed))) : 0)));
      asked++;
    },
    done: () => asked >= CYLINDER_ROUNDS,
    progress: () => asked / CYLINDER_ROUNDS,
    result: () => ({ cylinder: range(({ cylinder }) => cylinder), middle: range(({ sphere, cylinder }) => sphere + cylinder / 2) }),
  };
}

const quarter = (power: number) => Math.round(4 * power) / 4 || 0;

/** One power for the whole lens and one for the astigmatism, in the quarter steps lenses come in. */
export const prescription = (middle: number, cylinder: number | null) => ({
  sphere: quarter(middle - (cylinder ?? 0) / 2),
  cylinder: cylinder === null ? null : quarter(cylinder),
});
