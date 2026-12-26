import { CONFUSION, reach, type Axis } from "./light.ts";
import type { Threshold } from "./threshold.ts";

/** Ring sizes, in logMAR. Eight directions make a lucky guess rare, so fewer rings are needed. */
export const SHARPNESS = { min: -0.4, max: 1.4, choices: 8, trials: 30 };
/** The same rings from across the room, answered with an arm. Arms can't point down without looking like arms at rest. */
export const FAR = { min: -0.4, max: 1.4, choices: 5, trials: 30 };
/** Contrast, as log10 of how much darker the ring is than its background. */
export const FADING = { min: -2.4, max: 0, choices: 8, trials: 24 };
/** A second look through a pinhole only has to tell better from no better. */
export const PINHOLE = { ...SHARPNESS, trials: 18 };
/** How far a circle's line swings in and out, as log10 of arcminutes. Four circles are shown, and one of them is bent. */
export const BENT = { min: -1.2, max: 0.6, choices: 4, trials: 24 };
/** Healthy adults see swings of -0.80, give or take 0.12, and older ones about -0.70 (Ku and others, 2016). */
const BENT_LIMIT = -0.45;
/** Steps away from gray, as log10 of u′v′. Each kind of cone gets its own run, and the three are shuffled together. */
export const AXES = Object.keys(CONFUSION) as Axis[];
export const colorSearch = (axis: Axis) => ({ min: -2.6, max: Math.log10(reach(axis)), floor: -2.6, choices: 4, trials: 12 });

export type Finding = "normal" | "unclear" | "weak";

/** Only calls a circle test weak when the whole likely range lies past what healthy eyes need. */
export function judgeBent({ value, low, beyondRange }: Threshold): Finding {
  if (beyondRange || low > BENT_LIMIT) return "weak";
  return value > BENT_LIMIT ? "unclear" : "normal";
}

/** Only calls color vision weak when the whole likely range lies past what people with normal color vision need. */
export function judgeColor(axis: Axis, { value, low, beyondRange }: Threshold): Finding {
  const limit = Math.log10(CONFUSION[axis].limit);
  if (beyondRange || low > limit) return "weak";
  return value > limit ? "unclear" : "normal";
}
