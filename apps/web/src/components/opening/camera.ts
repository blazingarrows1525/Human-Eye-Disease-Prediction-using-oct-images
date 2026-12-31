/** Where things are before anybody scrolls, in pixels from the top left of the stage. */
export interface Layout {
  width: number;
  height: number;
  /** The middle of the eye and its radius. */
  eye: { x: number; y: number; radius: number };
  /** Where the menu ends, and where the button starts. */
  menu: number;
  button: number;
  /** Physical pixels per CSS pixel. */
  density: number;
}

export interface Pose {
  /** The middle of the eye's back, where the retina is, and how much larger than at rest everything is. */
  x: number;
  y: number;
  scale: number;
  /** How far the eye has turned to look up, in degrees. */
  tilt: number;
  /** How far the iris has risen, how much of the scan has come out of the retina, and how far it floats. In radii. */
  iris: number;
  scan: number;
  float: number;
  /** From 0, hidden, to 1. */
  name: number;
  words: number;
  line: number;
  caption: number;
  labels: { retina: number; iris: number; scan: number };
  /** How far the near things have slid past the camera. */
  past: number;
}

/** The part of the scroll that belongs to the scene, in screen heights. */
export const LENGTH = 3.7;
/** The largest iris picture has this many pixels, and its iris fills it. */
export const SHARPEST = 2048;
/** Sizes in radii of the iris. The scan is as large next to the retina as it is in the scene below. */
export const RETINA = 0.97;
export const SCAN = { width: 1.28 * RETINA, height: (1.28 * RETINA * 380) / 1536 };
/** How far away the camera is, in radii. */
export const FAR = 9;
/** With everything open: how far the parts have turned and risen. */
export const OPEN = { tilt: 62, iris: 1.66, float: 0.62 };

/** 0 before `from`, 1 after `to`, and a soft start and stop in between. */
export function ease(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
}
/** Comes between the first two moments and goes between the last two. */
const visit = (t: number, a: number, b: number, c: number, d: number) => ease(a, b, t) * (1 - ease(c, d, t));

/** Where a point of the turned stack lands on the screen, in radii from its middle. `up` is the height above the retina. */
export function project(x: number, y: number, up: number, tilt: number): [number, number] {
  const angle = (tilt * Math.PI) / 180;
  const depth = y * Math.sin(angle) + up * Math.cos(angle);
  const near = FAR / (FAR - depth);
  return [x * near, (y * Math.cos(angle) - up * Math.sin(angle)) * near];
}

/** The names stand in one column, this far right of the middle. In radii. */
export const COLUMN = 1.1;

/** The open stack, from its highest point to its lowest, in radii around the middle of the retina. */
export const REACH = {
  top: project(0, -1, OPEN.iris, OPEN.tilt)[1],
  bottom: project(0, RETINA, 0, OPEN.tilt)[1],
};

export const isWide = ({ width, height }: Pick<Layout, "width" | "height">) => width > height;

/** The camera right in front of the eye. */
export function closeUp(layout: Layout) {
  const { width, height, menu, button, density, eye } = layout;
  const room = button - menu;
  const wide = isWide(layout);
  const wanted = wide ? Math.min(0.75 * height, room - 24) : Math.min(width, room - 84);
  const across = Math.max(2 * eye.radius, Math.min(wanted, SHARPEST / density));
  const radius = across / 2;
  return {
    scale: radius / eye.radius,
    x: wide ? Math.min(0.64 * width, width - 40 - radius) : width / 2,
    y: wide ? menu + room / 2 : menu + 4 + radius,
  };
}

/** The camera far enough back for all parts and their names. */
export function openView(layout: Layout) {
  const { width, menu, button, eye } = layout;
  const wide = isWide(layout);
  const [top, bottom] = [menu + 10, button - (wide ? 20 : 74)];
  // On an upright screen the names stand beside the parts, and need this much next to them.
  const names = 116;
  const radius = Math.min((bottom - top) / (REACH.bottom - REACH.top), wide ? 0.19 * width : (width - 18 - names) / (1.03 + COLUMN));
  const spare = bottom - top - radius * (REACH.bottom - REACH.top);
  return {
    scale: radius / eye.radius,
    x: wide ? 0.5 * width : 18 + 1.03 * radius,
    y: bottom - spare / 2 - radius * REACH.bottom,
  };
}

/** Everything about one moment of the scroll. Nothing is remembered, so it runs backwards just as well. */
export function poseAt(t: number, layout: Layout): Pose {
  const { eye } = layout;
  const [close, open] = [closeUp(layout), openView(layout)];
  const zoomed = visit(t, 0, 1.1, 1.5, 1.95);
  const opened = visit(t, 1.5, 2, 3.25, LENGTH);
  const between = (rest: number, near: number, far: number) => rest + zoomed * (near - rest) + opened * (far - rest);
  return {
    x: between(eye.x, close.x, open.x),
    y: between(eye.y, close.y, open.y),
    scale: between(1, close.scale, open.scale),
    tilt: OPEN.tilt * visit(t, 1.55, 2.05, 3.3, 3.65),
    iris: OPEN.iris * visit(t, 1.8, 2.3, 3.15, 3.5),
    scan: visit(t, 2.12, 2.35, 3.08, 3.22),
    float: OPEN.float * visit(t, 2.25, 2.5, 3, 3.15),
    name: 1 - visit(t, 0.12, 0.55, 3.4, LENGTH),
    words: 1 - visit(t, 0.04, 0.32, 3.45, LENGTH),
    line: visit(t, 0.92, 1.08, 1.44, 1.56),
    caption: visit(t, 2.56, 2.66, 2.94, 3.02),
    labels: {
      retina: visit(t, 2.1, 2.2, 3.06, 3.12),
      iris: visit(t, 2.32, 2.42, 3.02, 3.08),
      scan: visit(t, 2.5, 2.6, 2.94, 3),
    },
    past: visit(t, 0, 0.95, 3.3, LENGTH),
  };
}

/** Less room than this between the menu and the button can't hold the open eye and its names. */
const LOWEST = 340;
export const canPin = ({ menu, button, eye }: Layout) => button - menu >= LOWEST && eye.radius >= 80;
