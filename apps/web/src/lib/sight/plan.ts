import { CONFUSION, reach, type Axis } from "./light.ts";
import type { Threshold } from "./threshold.ts";

/** Ring sizes, in logMAR. Eight directions make a lucky guess rare, so fewer rings are needed. */
export const SHARPNESS = { min: -0.4, max: 1.4, choices: 8, trials: 30 };
/** Contrast, as log10 of how much darker the ring is than its background. */
export const FADING = { min: -2.4, max: 0, choices: 8, trials: 24 };
/** Steps away from gray, as log10 of u′v′. Each kind of cone gets its own run, and the three are shuffled together. */
export const AXES = Object.keys(CONFUSION) as Axis[];
export const colorSearch = (axis: Axis) => ({ min: -2.6, max: Math.log10(reach(axis)), floor: -2.6, choices: 4, trials: 12 });

export type ColorAnswer = "normal" | "unclear" | "weak";

/** Only calls color vision weak when the whole likely range lies past what people with normal color vision need. */
export function judgeColor(axis: Axis, { value, low, beyondRange }: Threshold): ColorAnswer {
  const limit = Math.log10(CONFUSION[axis].limit);
  if (beyondRange || low > limit) return "weak";
  return value > limit ? "unclear" : "normal";
}
