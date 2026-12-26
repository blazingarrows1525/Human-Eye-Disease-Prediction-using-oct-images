import { MANY_MISSED, type FieldAnswer } from "./field.ts";
import type { Focus, Power } from "./focus.ts";
import type { Axis } from "./light.ts";
import type { LinesAnswer } from "./lines.ts";
import { judgeBent, type Finding } from "./plan.ts";
import type { ReadingAnswer } from "./reading.ts";
import type { Threshold } from "./threshold.ts";

export interface GridAnswer {
  straight: boolean;
  /** The squares somebody marked, as column and row counted from the dot in the middle. */
  marks: [number, number][];
}

export interface DryAnswer {
  /** How long they could go without blinking. */
  seconds: number;
  /** How many of the four usual complaints they have often. */
  complaints: number;
}

/** What one eye did in each test it took. */
export interface EyeResults {
  near?: Threshold;
  far?: Threshold;
  pinhole?: Threshold;
  /** What glasses would help, on top of anything worn during the tests. All tests together. */
  focus?: Focus;
  /** The same from each test alone, by the test's name. */
  powers?: Record<string, Power>;
  lines?: LinesAnswer;
  field?: FieldAnswer;
  reading?: ReadingAnswer;
  bent?: Threshold;
  grid?: GridAnswer;
}

export interface Results {
  right: EyeResults;
  left: EyeResults;
  /** Whether they kept glasses or contact lenses on. Then a power is only what is missing from those. */
  worn?: boolean;
  contrast?: Threshold;
  color?: Record<Axis, Finding>;
  dry?: DryAnswer;
}

export type Found = Partial<Results>;
export const NOTHING: Results = { right: {}, left: {} };
function mergeEye(old: EyeResults, found: EyeResults = {}): EyeResults {
  const powers = { ...old.powers, ...found.powers };
  return { ...old, ...found, ...(Object.keys(powers).length && { powers }) };
}
export const merge = (old: Results, found: Found): Results => ({
  ...old,
  ...found,
  right: mergeEye(old.right, found.right),
  left: mergeEye(old.left, found.left),
});
/** What is left once other glasses are on: everything that looks at the retina, and nothing about focus. */
export const withoutFocus = (results: Results): Results => {
  const keep = ({ grid, field, bent }: EyeResults): EyeResults => ({ ...(grid && { grid }), ...(field && { field }), ...(bent && { bent }) });
  const { worn: _, ...rest } = results;
  return { ...rest, right: keep(results.right), left: keep(results.left) };
};

export const isEmpty = ({ right, left, worn: _, ...both }: Results) => ![right, left, both].some((part) => Object.keys(part).length);

export type Urgency = "now" | "soon" | "glasses" | "routine";
export type Reason =
  | "half-missing"
  | "bent-lines"
  | "gaps"
  | "bent-circle"
  | "not-sharp"
  | "uneven"
  | "faint"
  | "weak-blue"
  | "very-short-sighted"
  | "short-sighted"
  | "long-sighted"
  | "astigmatism"
  | "pinhole-helps"
  | "reading-glasses";

/** Worse than 6/12, or 20/40, is where the World Health Organization starts to speak of impaired sight. */
const IMPAIRED = 0.3;
/** Below 1.5 on the chart doctors use for contrast (Pelli-Robson) points to impaired sight. */
const FAINT = -1.5;
/** A pinhole that wins this much, in logMAR, shows that focus is the problem and not the eye behind it. */
export const PINHOLE_GAIN = 0.15;
/** Dry eyes are likely below 12.4 seconds without a blink (Inomata and others, 2018). */
export const SHORT_STARE = 12.4;
/** Less astigmatism than this is common, and few people notice it. */
const ASTIGMATISM = -0.75;
/** From about here on, the eye is long enough to stretch the retina, and it can tear or wear thin. */
const VERY_SHORT = -6;

const URGENCY: Record<Reason, Urgency> = {
  "half-missing": "now",
  "bent-lines": "now",
  gaps: "soon",
  "bent-circle": "soon",
  "not-sharp": "soon",
  uneven: "soon",
  faint: "soon",
  "weak-blue": "soon",
  "very-short-sighted": "soon",
  "short-sighted": "glasses",
  "long-sighted": "glasses",
  astigmatism: "glasses",
  "pinhole-helps": "glasses",
  "reading-glasses": "glasses",
};

export const pinholeHelps = ({ near, pinhole }: EyeResults) => Boolean(near && pinhole && near.value - pinhole.value >= PINHOLE_GAIN);

export const hasAstigmatism = ({ lines }: EyeResults) => Boolean(lines?.cylinder && lines.cylinder.value <= ASTIGMATISM && lines.cylinder.high < 0);

/** The same half gone in both eyes comes from the brain, not from either eye. */
function sameHalfMissing(right?: FieldAnswer, left?: FieldAnswer): boolean {
  if (right?.trust !== "good" || left?.trust !== "good") return false;
  return [1, -1].some((side) => [right, left].every(({ missed }) => {
    const there = missed.filter(([x]) => side * x > 0).length;
    return there >= 2 * MANY_MISSED - 1 && there >= 0.8 * missed.length;
  }));
}

export function advise(results: Results): { urgency: Urgency; reasons: Reason[] } {
  const eyes = [results.right, results.left];
  const reasons: Reason[] = [];
  if (sameHalfMissing(results.right.field, results.left.field)) reasons.push("half-missing");
  if (eyes.some(({ grid }) => grid?.straight === false)) reasons.push("bent-lines");
  if (reasons.length) return { urgency: "now", reasons };

  if (eyes.some(({ field }) => field?.trust === "good" && field.missed.length >= MANY_MISSED)) reasons.push("gaps");
  if (eyes.some(({ bent }) => bent && judgeBent(bent) === "weak")) reasons.push("bent-circle");

  const is = (distance: Focus["distance"]) => eyes.some(({ focus }) => focus?.distance === distance);
  /** Blur that the right glasses would take away, at every distance or only up close. */
  const explained = (eye: EyeResults) => eye.focus?.distance === "short-sighted" || eye.focus?.distance === "long-sighted" || hasAstigmatism(eye) || pinholeHelps(eye);
  const explainedNear = (eye: EyeResults) => explained(eye) || Boolean(eye.focus?.reading);
  const blurred = (sight?: Threshold) => Boolean(sight && sight.value > IMPAIRED);
  if (eyes.some((eye) => eye.focus?.dull || (blurred(eye.near) && !explainedNear(eye)) || (blurred(eye.far) && !explained(eye)))) reasons.push("not-sharp");
  const [right, left] = eyes.map(({ near }) => near);
  if (right && left && !eyes.some(explainedNear) && (right.low > left.high || left.low > right.high)) reasons.push("uneven");
  if (results.contrast && results.contrast.value > FAINT) reasons.push("faint");
  // Eye diseases dull blue before red and green, which are what people are born without (Simunovic, 2016).
  if (results.color?.tritan === "weak") reasons.push("weak-blue");
  if (!results.worn && eyes.some(({ focus }) => focus?.distance === "short-sighted" && focus.glasses <= VERY_SHORT)) reasons.push("very-short-sighted");
  else if (is("short-sighted")) reasons.push("short-sighted");
  if (is("long-sighted")) reasons.push("long-sighted");
  if (eyes.some(hasAstigmatism)) reasons.push("astigmatism");
  const named = is("short-sighted") || is("long-sighted") || eyes.some(hasAstigmatism);
  if (!named && eyes.some(pinholeHelps)) reasons.push("pinhole-helps");
  if (eyes.some(({ focus }) => focus?.reading)) reasons.push("reading-glasses");

  const urgency = (["soon", "glasses"] as const).find((level) => reasons.some((reason) => URGENCY[reason] === level)) ?? "routine";
  return { urgency, reasons };
}
