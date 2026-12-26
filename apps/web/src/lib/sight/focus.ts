import { chanceOfRight } from "./threshold.ts";

/**
 * Works out what glasses an eye needs from everything it can and can't see sharply.
 *
 * A short-sighted eye sees sharply only up to a certain distance, and one divided by that distance in meters is the power
 * of the glasses it needs. Luo and others built an app on this (2022), and glasses chosen with it brought 200 eyes from
 * 20/74 to 20/21 on average (2026). An eye that needs plus power has no such distance, until it looks through somebody's
 * reading glasses: those move everything nearer by a power that is printed on them. Every answer in every test narrows
 * the same estimate down.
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

interface View {
  /** From the eye to the screen, in millimeters. */
  distance: number;
  /** The power of reading glasses worn for the test, in diopters. */
  lens?: number;
}

/** A ring, or anything else that is either made out or not. */
export interface Look extends View {
  level: number;
  choices: number;
  right: boolean;
  /** Seen through a tiny hole, which takes most of the blur away. */
  pinhole?: boolean;
}

/** Red and green side by side: was red the sharper one? */
export interface Tint extends View {
  red: boolean;
}

export type Answer = Look | Tint;

/** A number, and the two between which the truth most likely lies. */
export interface Range {
  value: number;
  low: number;
  high: number;
}

/** What one test, or all of them together, say about the power an eye needs. */
export interface Power {
  /** The best guess, in diopters. With astigmatism this is the middle between both powers. */
  glasses: number;
  /** All powers in between fit the answers. At `STRONGEST` or `MOST_PLUS` there is no telling where they end. */
  low: number;
  high: number;
}
export const STRONGEST = -10;
export const MOST_PLUS = 4;

export interface Focus extends Power {
  distance: "fine" | "short-sighted" | "long-sighted" | "unclear";
  focusing: number;
  /** Whether near things are blurry because the eye no longer focuses close enough. */
  reading: boolean;
  /** Whether nothing was sharp from any distance. Then it needs very strong glasses, or glasses aren't what it needs. */
  dull: boolean;
  /** What reading glasses add to the glasses for distance. */
  add: Range;
}

/** Lengths that a sheet of paper gives everybody, in millimeters. Each is about 1.4 times the one before. */
export const PAPER = { a4: [148, 210, 297, 420, 594, 891], letter: [140, 216, 279, 432, 559, 838] };
export type Paper = keyof typeof PAPER;
/** Glasses sit this far in front of the eye, and so does the bridge of the nose, where the paper is held. */
export const VERTEX = 12;
export const fromPaper = (paper: Paper) => PAPER[paper].map((side) => side + VERTEX);

export const SLOPE = 7;
export const LAPSE = 0.03;
/** Where people hold a book or a phone, in diopters. */
const BOOK = 2.5;
/** A hole of a millimeter lets through about a third of the width of an ordinary pupil. */
const PINHOLE = 0.35;
/** Worse than 20/50, in logMAR. */
const DULL = 0.4;
/** Rings from one place, before they say how sharp the eye is there. */
const ENOUGH = 6;
/** The eye bends red and green light about 0.4 diopters apart, half of it on either side of white light. */
const HALF_TINT = 0.2;
/** How finely people tell which color is sharper, in diopters. */
const TINT_BLUR = 0.12;

const steps = (from: number, to: number, step: number) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => from + i * step);

/** Near the eye, focus is needed. Far from it, none is. A lens in front does part of the work. */
const pullOf = ({ distance }: View) => 1000 / (distance - VERTEX);

/** How far out of focus this is, in diopters: above zero when it's too far away to focus on, below when it's too near. */
function missBy(view: View, { glasses, focusing }: Eyesight): number {
  const needs = pullOf(view) + glasses - (view.lens ?? 0);
  return needs < 0 ? -needs : Math.min(0, focusing - needs);
}

/** The smallest ring this eye can read there, in logMAR. */
export function limitAt(view: View & { pinhole?: boolean }, eye: Eyesight): number {
  const off = missBy(view, eye) * (view.pinhole ? PINHOLE : 1);
  return 0.5 * Math.log10(10 ** (2 * eye.best) + (eye.blur * off) ** 2);
}

export const chanceAt = (look: Omit<Look, "right">, eye: Eyesight) =>
  chanceOfRight(look.level, { threshold: limitAt(look, eye), slope: SLOPE, lapse: LAPSE }, look.choices);

/** Past the far point the image falls in front of the retina, where red, which bends least, comes closest to it. */
export const chanceOfRed = (view: View, eye: Eyesight) => LAPSE + (1 - 2 * LAPSE) / (1 + Math.exp(-(missBy(view, eye) - HALF_TINT) / TINT_BLUR));

const chanceOf = (answer: Answer, eye: Eyesight) => {
  if ("red" in answer) return answer.red ? chanceOfRed(answer, eye) : 1 - chanceOfRed(answer, eye);
  return answer.right ? chanceAt(answer, eye) : 1 - chanceAt(answer, eye);
};

/** Opticians give what is missing up close, while leaving the eye half of its own focus in reserve. */
const addFor = ({ focusing }: Eyesight) => Math.max(0, BOOK - focusing / 2);

/** Every kind of eye there is, more or less. */
const EYES: Eyesight[] = steps(STRONGEST, MOST_PLUS, 0.25).flatMap((glasses) =>
  [0.25, 0.75, 1.5, 2.25, 3, 4, 5, 8].flatMap((focusing) =>
    [-0.2, -0.1, 0, 0.1, 0.25, 0.5, 0.8].flatMap((best) => [1.8, 2.6, 3.6].map((blur) => ({ glasses, focusing, best, blur }))),
  ),
);
// Most people need weak glasses or none, and few eyes stay unsharp whatever the glasses.
const USUAL = EYES.map(({ glasses, best }) => Math.exp(-Math.abs(glasses) / (glasses < 0 ? 5 : 1)) * Math.exp(-3 * Math.max(0, best)));
/** A power fits the answers unless it makes them this many times less likely than the best one does. */
const FITS = 0.3;
/** Seats, sheets of paper and the labels of lenses are never exact, and eyes don't hold their focus still. In diopters. */
const SLACK = 0.5;
export const loosen = (value: number, edge: number) => value + Math.sign(edge - value) * Math.hypot(edge - value, SLACK);

/** Eyes less likely than this make no difference to what to ask next. */
const NEGLIGIBLE = 1e-5;

/** How far apart the values still in play are expected to be after a question with these chances of a yes. */
export function spreadAfter(weights: number[], values: number[], chance: (index: number) => number): number {
  let [p, sum, all, allSum, allSquares] = [0, 0, 0, 0, 0];
  for (let i = 0; i < weights.length; i++) {
    const [weight, value] = [weights[i], values[i]];
    const yes = weight * chance(i);
    p += yes;
    sum += yes * value;
    all += weight;
    allSum += weight * value;
    allSquares += weight * value * value;
  }
  return allSquares - sum ** 2 / p - (allSum - sum) ** 2 / (all - p);
}

interface Options {
  /** How many questions to ask. */
  rounds?: number;
  /** What the questions are chosen to find out. */
  wanted?: "glasses" | "add";
}

export function startFocus(answers: Answer[] = [], { rounds = 24, wanted = "glasses" }: Options = {}) {
  let belief = USUAL;
  let asked = 0;
  /** From where rings were seen, and how many. Places a tenth apart count as one. */
  const places = new Map<string, { view: View; rings: number }>();

  function learn(answer: Answer) {
    if ("level" in answer && !answer.pinhole) {
      const place = `${Math.round(10 * Math.log(answer.distance))} ${answer.lens ?? 0}`;
      places.set(place, { view: answer, rings: (places.get(place)?.rings ?? 0) + 1 });
    }
    const updated = belief.map((weight, i) => (weight ? weight * chanceOf(answer, EYES[i]) : 0));
    const total = updated.reduce((sum, p) => sum + p, 0);
    belief = updated.map((p) => p / total);
  }
  answers.forEach(learn);

  /** The eyes still in play, with what is wanted to know about each. */
  function inPlay() {
    const eyes: Eyesight[] = [];
    const weights: number[] = [];
    belief.forEach((weight, i) => {
      if (weight > NEGLIGIBLE) eyes.push(EYES[i]), weights.push(weight);
    });
    return { eyes, weights, values: eyes.map((eye) => (wanted === "add" ? addFor(eye) : eye.glasses)) };
  }

  /** The distance to look from, and how large the ring should be there. */
  function next(distances: number[], finest: (distance: number) => number, lens = 0): { distance: number; level: number } {
    const { eyes, weights, values } = inPlay();
    let [found, least] = [{ distance: distances[0], level: finest(distances[0]) }, Infinity];
    for (const distance of distances) {
      const limits = eyes.map((eye) => Math.exp(SLOPE * limitAt({ distance, lens }, eye)));
      for (const level of steps(Math.max(0, Math.ceil(10 * finest(distance)) / 10), 0.9, 0.1)) {
        const ease = Math.exp(-SLOPE * level);
        const left = spreadAfter(weights, values, (i) => 0.125 + (0.875 - LAPSE) / (1 + ease * limits[i]));
        if (left < least) [found, least] = [{ distance, level }, left];
      }
    }
    return found;
  }

  /** The distance from which red and green tell the most. */
  function nextTint(distances: number[], lens = 0): number {
    const { eyes, weights, values } = inPlay();
    const left = distances.map((distance) => spreadAfter(weights, values, (i) => chanceOfRed({ distance, lens }, eyes[i])));
    return distances[left.indexOf(Math.min(...left))];
  }

  const mean = (of: (eye: Eyesight) => number) => EYES.reduce((sum, eye, i) => sum + of(eye) * belief[i], 0);
  const chanceThat = (holds: (eye: Eyesight) => boolean) => mean((eye) => (holds(eye) ? 1 : 0));

  /** How large a ring has to be for this eye to read it from there. */
  const limit = (view: View) => mean((eye) => limitAt(view, eye));

  /**
   * The powers with which some kind of eye could have given these answers. How common those eyes are doesn't count here:
   * otherwise a test that can't see a power would claim to rule it out.
   */
  function fitting(): { low: number; high: number } {
    const powers = steps(STRONGEST, MOST_PLUS, 0.25);
    const each = EYES.length / powers.length;
    const fits = powers.map((_, i) => {
      let most = 0;
      for (let k = i * each; k < (i + 1) * each; k++) most = Math.max(most, belief[k] / USUAL[k]);
      return most;
    });
    const enough = FITS * Math.max(...fits);
    return { low: powers[fits.findIndex((fit) => fit >= enough)], high: powers[fits.findLastIndex((fit) => fit >= enough)] };
  }

  function addRange(): Range {
    const shares = [...new Set(EYES.map(addFor))].sort((a, b) => a - b).map((add) => ({ add, share: chanceThat((eye) => addFor(eye) === add) }));
    const at = (part: number) => {
      let sum = 0;
      return (shares.find(({ share }) => (sum += share) >= part) ?? shares[shares.length - 1]).add;
    };
    return { value: mean(addFor), low: at(0.1), high: at(0.9) };
  }

  function result(): Focus {
    const glasses = mean((eye) => eye.glasses);
    const { low, high } = fitting();
    const known = [...places.values()].filter(({ rings }) => rings >= ENOUGH);
    // Weaker glasses than this hardly change what somebody can read across a room.
    const short = chanceThat((eye) => eye.glasses <= -0.75);
    const long = chanceThat((eye) => eye.glasses >= 0.75);
    return {
      glasses,
      low: low === STRONGEST ? low : Math.max(STRONGEST, loosen(glasses, Math.min(low, glasses - 0.01))),
      high: high === MOST_PLUS ? high : Math.min(MOST_PLUS, loosen(glasses, Math.max(high, glasses + 0.01))),
      distance: short > 0.8 ? "short-sighted" : long > 0.8 ? "long-sighted" : short < 0.3 ? "fine" : "unclear",
      focusing: mean((eye) => eye.focusing),
      reading: chanceThat((eye) => BOOK + eye.glasses - eye.focusing > 0.5) > 0.7,
      dull: known.length > 1 && known.every(({ view }) => limit(view) > DULL),
      add: addRange(),
    };
  }

  return {
    next,
    nextTint,
    limit,
    answer(answer: Answer) {
      learn(answer);
      asked++;
    },
    done: () => asked >= rounds,
    progress: () => asked / rounds,
    result,
  };
}
