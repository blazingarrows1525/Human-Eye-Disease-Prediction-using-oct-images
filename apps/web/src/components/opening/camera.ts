import { opened, PARTS, row, VIEWS, type Axis } from "./anatomy.ts";

/** Where things are before anybody scrolls, in pixels from the top left of the stage. */
export interface Layout {
  width: number;
  height: number;
  /** The middle of the iris and its radius. */
  eye: { x: number; y: number; radius: number };
  /** Where the menu ends, and where the button starts. */
  menu: number;
  button: number;
  /** Physical pixels per CSS pixel. */
  density: number;
}

export interface Pose {
  /** The middle of the eye. */
  x: number;
  y: number;
  /** Pixels per millimeter. */
  size: number;
  /** How much of the photographed iris shows, and how much of the whole eye behind it. From 0 to 1, like all below. */
  iris: number;
  globe: number;
  /** How far the eye has turned aside, and how far its parts have come apart. */
  turn: number;
  apart: number;
  /** The separate parts instead of the whole eye. */
  parts: number;
  name: number;
  words: number;
  line: number;
  caption: number;
  /** How far the near things have slid past the camera. */
  past: number;
}

/** The part of the scroll that belongs to the scene, in screen heights. */
export const LENGTH = 4.8;
/** The largest iris picture has this many pixels, and its iris fills it. */
export const SHARPEST = 2048;
/** The radius of the iris picture, in millimeters. */
export const IRIS = 6.04;

/** On upright screens the names stand beside the parts, and need this many pixels. */
export const NAMES_BESIDE = 128;
/** The names above and below the row, the one behind its end, and the two lines under it on upright screens. */
const [NAMES_AROUND, LAST_NAME, WORDS_BELOW] = [64, 150, 76];

/** 0 before `from`, 1 after `to`, and a soft start and stop in between. */
export function ease(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
}
/** Comes between the first two moments and goes between the last two. */
const visit = (t: number, a: number, b: number, c: number, d: number) => ease(a, b, t) * (1 - ease(c, d, t));

/** A value that rests at each stop and moves softly from one to the next. */
function along(t: number, stops: readonly (readonly [number, number, number])[], start: number): number {
  return stops.reduce((value, [from, to, next]) => value + ease(from, to, t) * (next - value), start);
}

export const isWide = ({ width, height }: Pick<Layout, "width" | "height">) => width > height;
export const axisOf = (layout: Pick<Layout, "width" | "height">): Axis => (isWide(layout) ? "wide" : "tall");

/** The camera right in front of the iris. */
export function closeUp(layout: Layout) {
  const { width, height, menu, button, density, eye } = layout;
  const room = button - menu;
  const wide = isWide(layout);
  const wanted = wide ? Math.min(0.75 * height, room - 24) : Math.min(width, room - 84);
  const across = Math.max(2 * eye.radius, Math.min(wanted, SHARPEST / density));
  const radius = across / 2;
  return {
    size: radius / IRIS,
    x: wide ? Math.min(0.64 * width, width - 40 - radius) : width / 2,
    y: wide ? menu + room / 2 : menu + 4 + radius,
  };
}

/** The eye fades out toward the menu, and on upright screens also toward the words at the bottom. */
export function edges(layout: Layout) {
  const { menu, button } = layout;
  return { top: menu, bottom: isWide(layout) ? null : button - WORDS_BELOW };
}

/** Far enough back for the whole eye with its muscles. */
export function wholeEye(layout: Layout) {
  const { width, menu, button } = layout;
  const room = (edges(layout).bottom ?? button) - menu;
  const { turn } = VIEWS[axisOf(layout)];
  const [x, y, across, down] = turn[turn.length - 1];
  const size = Math.min((0.86 * room) / down, (0.9 * width) / across);
  return { size, x: width / 2 - (x + across / 2) * size, y: menu + room / 2 - (y + down / 2) * size };
}

/** The opened eye. It is longer than the screen, so the camera glides along it from the first moment to the last. */
export function openView(layout: Layout) {
  const { width, menu, button } = layout;
  const axis = axisOf(layout);
  const { away } = VIEWS[axis];
  const ends = row(axis);
  if (axis === "wide") {
    const [room, edge] = [button - menu, Math.max(24, 0.04 * width)];
    const long = ends.right - ends.left;
    // As large as the names above and below allow, but never so small that the row leaves half the screen empty.
    const size = Math.min((room - 2 * NAMES_AROUND - 20) / 31, Math.max((width - 2 * edge - LAST_NAME) / long, (0.5 * room) / 23.2));
    const spare = width - 2 * edge - LAST_NAME - long * size;
    const first = spare > 0 ? edge + spare / 2 - ends.left * size : edge - ends.left * size;
    const last = spare > 0 ? first : first + spare;
    // Whatever is in the middle of the screen is also near the middle of its height, a little lower, away from the menu.
    const height = (x: number) => menu + 0.54 * room - ((width / 2 - x) / away[0]) * away[1] * 0.8;
    return { size, from: { x: first, y: height(first) }, to: { x: last, y: height(last) } };
  }
  const [top, bottom] = [menu + 24, button - WORDS_BELOW - 12];
  const widest = Math.max(...PARTS.map((part) => opened(axis, part)[2]));
  const size = Math.min((width - 14 - NAMES_BESIDE) / widest, (bottom - top) / 52);
  const spare = width - 14 - NAMES_BESIDE - widest * size;
  const x = 10 + 0.4 * spare - ends.left * size;
  return { size, from: { x, y: top - ends.top * size }, to: { x, y: bottom - 56 - ends.bottom * size } };
}

/** Everything about one moment of the scroll. Nothing is remembered, so it runs backwards just as well. */
export function poseAt(t: number, layout: Layout): Pose {
  const { eye } = layout;
  const [close, whole, open] = [closeUp(layout), wholeEye(layout), openView(layout)];
  const rest = eye.radius / IRIS;
  const glide = ease(2.86, 3.62, t);
  const at = (key: "x" | "y") => open.from[key] + glide * (open.to[key] - open.from[key]);
  const move = (start: number, near: number, all: number, far: number) =>
    along(t, [[0, 1.1, near], [1.44, 1.9, all], [2.2, 2.78, far], [3.72, 4.18, all], [4.36, LENGTH, start]], start);
  return {
    x: move(eye.x, close.x, whole.x, at("x")),
    y: move(eye.y, close.y, whole.y, at("y")),
    size: Math.exp(move(Math.log(rest), Math.log(close.size), Math.log(whole.size), Math.log(open.size))),
    iris: 1 - visit(t, 1.74, 1.84, 4.42, 4.52),
    globe: visit(t, 1.6, 1.74, 4.52, 4.64),
    turn: visit(t, 1.8, 2.2, 4.16, 4.46),
    apart: visit(t, 2.26, 2.8, 3.72, 4.12),
    parts: visit(t, 2.2, 2.24, 4.12, 4.16),
    name: 1 - visit(t, 0.12, 0.55, 4.5, LENGTH),
    words: 1 - visit(t, 0.04, 0.32, 4.55, LENGTH),
    line: visit(t, 0.92, 1.06, 1.36, 1.46),
    caption: visit(t, 2.76, 2.86, 3.62, 3.7),
    past: visit(t, 0, 0.95, 4.4, LENGTH),
  };
}

/** The names come one after another while the camera passes, and leave together before the parts move. */
export const nameAt = (t: number, i: number) => visit(t, 2.68 + 0.055 * i, 2.76 + 0.055 * i, 3.62, 3.7);

/** Less room than this between the menu and the button can't hold the open eye and its names. */
const LOWEST = 340;
export const canPin = ({ menu, button, eye }: Layout) => button - menu >= LOWEST && eye.radius >= 80;
