/**
 * Side vision. A dot flashes somewhere around the point somebody looks at, they click where it was, and that is where
 * they look next. The eye goes to the dot by itself, so nobody has to stare at one point for minutes, and a dot far to
 * one side fits on a small screen. Chen and others showed that this works on a web page (Perimouse, 2024 and 2026).
 */

type Eye = "right" | "left";
/** Degrees to the right and up from where the eye looks. */
export type Spot = readonly [x: number, y: number];
/** Millimeters to the right and up from the middle of the screen. */
export type Point = readonly [x: number, y: number];

export interface Flash {
  kind: "spot" | "blind" | "nothing";
  /** Where the eye should be looking. */
  from: Point;
  spot: Spot | null;
  at: Point | null;
}

export interface FieldAnswer {
  /** Spots where a dot went unseen twice. */
  missed: Spot[];
  /** Whether the answers can be believed: some people click at nothing, and some look with the wrong eye. */
  trust: "good" | "clicks" | "uncovered";
}

/** With five of the 42 spots missed, a hospital's own machine nearly always finds damage too (Shen and others, 2026). */
export const MANY_MISSED = 5;
/** The dot fills half a degree and is a little lighter than the gray behind it. */
export const FLASH = { degrees: 0.52, background: 100, dot: 117, milliseconds: 200 };

const RADIANS = Math.PI / 180;
/** Where the optic nerve leaves the right eye, nothing can be seen. */
const BLIND: Spot = [15.5, -1.5];
const [BLANKS, BLINDS] = [5, 4];
/** Dots stay this far from the screen's edge, in millimeters. */
const EDGE = 6;

/** The spots hospitals test (the 24-2 pattern), without its outer ends and the two on the blind spot. */
export function spotsFor(eye: Eye): Spot[] {
  const rows: [number, number][] = [15, 9, 3, -3, -9, -15].map((y) => [y, Math.abs(y) === 15 ? 15 : 21]);
  const side = eye === "right" ? 1 : -1;
  return rows
    .flatMap(([y, end]) => Array.from({ length: end / 3 + 1 }, (_, i) => [6 * i - end, y] as Spot))
    .filter(([x, y]) => !(x === 15 && Math.abs(y) === 3))
    .map(([x, y]) => [side * x, y] as Spot);
}

/** Where on the screen a direction ends, for an eye in front of the screen's middle that looks at `from`. */
export function project([a, b]: Point, [x, y]: Spot, distance: number): Point {
  const flat = Math.hypot(distance, a);
  const whole = Math.hypot(flat, b);
  const ahead = [a / whole, b / whole, distance / whole];
  const right = [distance / flat, 0, -a / flat];
  const up = [ahead[1] * right[2], ahead[2] * right[0] - ahead[0] * right[2], -ahead[1] * right[0]];
  const [tx, ty] = [Math.tan(x * RADIANS), Math.tan(y * RADIANS)];
  const towards = ahead.map((n, i) => n + tx * right[i] + ty * up[i]);
  return [(towards[0] * distance) / towards[2], (towards[1] * distance) / towards[2]];
}

interface Options {
  eye: Eye;
  /** The free part of the screen, and how far away the eye is, in millimeters. */
  width: number;
  height: number;
  distance: number;
  roll: () => number;
}

/** The farthest somebody can sit so that every spot still fits on the screen. */
export const farthestSeat = (width: number, height: number) =>
  Math.min((width - 2 * EDGE) / Math.tan(22 * RADIANS), (height - 2 * EDGE) / Math.tan(16 * RADIANS));

export function startField({ eye, width, height, distance, roll }: Options) {
  const spots = spotsFor(eye).map((spot) => ({ spot, misses: 0 }));
  const blind: Spot = eye === "right" ? BLIND : [-BLIND[0], BLIND[1]];
  const extras = [...Array(BLANKS).fill("nothing"), ...Array(BLINDS).fill("blind")] as ("nothing" | "blind")[];
  let open = [...spots];
  const total = open.length + extras.length;
  let from: Point = [0, 0];
  let current: Flash | null = null;
  let clicksAtNothing = 0;
  let blindSeen = 0;

  const fits = ([x, y]: Point) => Math.abs(x) <= width / 2 - EDGE && Math.abs(y) <= height / 2 - EDGE;
  const reach = (point: Point) => open.filter(({ spot }) => fits(project(point, spot, distance)));
  const pick = <T,>(list: T[]) => list[Math.floor(list.length * roll())];

  /** The place to look from which most of the spots left can be tested. */
  function bestPlace(): Point {
    let best: { point: Point; count: number } = { point: [0, 0], count: -1 };
    for (let i = 0; i < 9; i++) {
      for (let j = 0; j < 7; j++) {
        const point: Point = [((i - 4) / 4) * (width / 2 - 2 * EDGE), ((j - 3) / 3) * (height / 2 - 2 * EDGE)];
        const count = reach(point).length + 0.5 * roll();
        if (count > best.count) best = { point, count };
      }
    }
    return best.point;
  }

  function next(): Flash {
    let near = reach(from);
    if (open.length && !near.length) {
      from = bestPlace();
      near = reach(from);
      // Too small a screen for this spot from anywhere: nobody can be blamed for missing it.
      if (!near.length) {
        open = [];
        return next();
      }
    }
    const extra = extras[Math.floor(extras.length * roll())];
    const blindAt = project(from, blind, distance);
    if (extra && (!open.length || roll() < extras.length / (extras.length + open.length)) && (extra === "nothing" || fits(blindAt))) {
      extras.splice(extras.indexOf(extra), 1);
      current = extra === "nothing" ? { kind: extra, from, spot: null, at: null } : { kind: extra, from, spot: blind, at: blindAt };
    } else if (near.length) {
      const { spot } = pick(near);
      current = { kind: "spot", from, spot, at: project(from, spot, distance) };
    } else {
      // Only checks of the blind spot are left, and they don't fit from here.
      from = [eye === "right" ? -width / 5 : width / 5, 0];
      if (!fits(project(from, blind, distance))) extras.length = 0;
      current = { kind: "nothing", from, spot: null, at: null };
    }
    return current;
  }

  /** `click` is where they say the dot was, or null if they saw none. */
  function answer(click: Point | null) {
    if (!current) return;
    const { kind, spot, at } = current;
    current = null;
    if (!spot || !at) {
      if (click) clicksAtNothing++;
      return;
    }
    // People point less exactly at dots farther out.
    const room = Math.max(3.5, 0.35 * Math.hypot(...spot));
    const found = click !== null && Math.hypot(click[0] - at[0], click[1] - at[1]) < distance * Math.tan(room * RADIANS);
    if (kind === "blind") {
      if (found) blindSeen++;
      return;
    }
    const place = open.find((other) => other.spot === spot);
    if (!place) return;
    if (found) from = at;
    else place.misses++;
    if (found || place.misses === 2) open = open.filter((other) => other !== place);
  }

  return {
    next,
    answer,
    done: () => !open.length && !extras.length,
    progress: () => 1 - (open.length + extras.length) / total,
    result: (): FieldAnswer => ({
      missed: spots.filter(({ misses }) => misses === 2).map(({ spot }) => spot),
      trust: blindSeen > BLINDS / 2 - 1 ? "uncovered" : clicksAtNothing > BLANKS / 3 ? "clicks" : "good",
    }),
  };
}
