import type { Axis } from "./light.ts";
import type { ColorAnswer } from "./plan.ts";
import type { Threshold } from "./threshold.ts";

export interface GridAnswer {
  straight: boolean;
  /** The squares somebody marked, as column and row counted from the dot in the middle. */
  marks: [number, number][];
}

export interface Results {
  sharpRight?: Threshold;
  sharpLeft?: Threshold;
  contrast?: Threshold;
  color?: Record<Axis, ColorAnswer>;
  gridRight?: GridAnswer;
  gridLeft?: GridAnswer;
}

export type Reason = "bent-lines" | "not-sharp" | "uneven" | "faint";

/** Worse than 6/12, or 20/40, is where the World Health Organization starts to speak of impaired sight. */
const IMPAIRED = 0.3;
/** Below 1.5 on the chart doctors use for contrast (Pelli-Robson) points to impaired sight. */
const FAINT = -1.5;

export function advise(results: Results): { urgency: "now" | "soon" | "routine"; reasons: Reason[] } {
  const { sharpRight: right, sharpLeft: left, contrast, gridRight, gridLeft } = results;
  if (gridRight?.straight === false || gridLeft?.straight === false) return { urgency: "now", reasons: ["bent-lines"] };
  const reasons: Reason[] = [];
  if ([right, left].some((eye) => eye && eye.value > IMPAIRED)) reasons.push("not-sharp");
  if (right && left && (right.low > left.high || left.low > right.high)) reasons.push("uneven");
  if (contrast && contrast.value > FAINT) reasons.push("faint");
  return { urgency: reasons.length ? "soon" : "routine", reasons };
}
