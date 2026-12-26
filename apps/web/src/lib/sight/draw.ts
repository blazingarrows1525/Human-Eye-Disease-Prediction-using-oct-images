import { DOTS, fromLight, reach, shade, toLight, type Axis } from "./light.ts";

type Roll = () => number;

/** Rounds up or down at random, so that many pixels together show shades between two steps of the screen. */
const dither = (code: number, roll: Roll) => Math.floor(code + roll());

/** Directions count from the right and turn left, in eighths of a circle. */
export const angleOf = (direction: number) => (direction * Math.PI) / 4;

interface Ring {
  /** The width of the gap, in pixels. It needn't be whole. */
  gap: number;
  direction: number;
  background: number;
  ink: number;
  roll: Roll;
}

const SAMPLES = 8;

/** The standard ring of eye research (ISO 8596): five gaps wide, one gap thick. */
export function drawRing({ gap, direction, background, ink, roll }: Ring): { pixels: Uint8ClampedArray<ArrayBuffer>; size: number } {
  const size = 2 * Math.ceil(2.5 * gap + 1.5);
  const pixels = new Uint8ClampedArray(4 * size * size);
  const cos = Math.cos(angleOf(direction));
  const sin = Math.sin(angleOf(direction));

  function inked(x: number, y: number): boolean {
    const r = Math.hypot(x, y);
    const along = x * cos + y * sin;
    const across = y * cos - x * sin;
    return r >= 1.5 * gap && r <= 2.5 * gap && !(along > 0 && Math.abs(across) < gap / 2);
  }

  /** How much of a pixel the ring fills. Only pixels on an edge need a close look. */
  function covered(x: number, y: number): number {
    const r = Math.hypot(x, y);
    if (r < 1.5 * gap - 1 || r > 2.5 * gap + 1) return 0;
    let hits = 0;
    for (let i = 0; i < SAMPLES * SAMPLES; i++) {
      const dx = ((i % SAMPLES) + 0.5) / SAMPLES - 0.5;
      const dy = (Math.floor(i / SAMPLES) + 0.5) / SAMPLES - 0.5;
      if (inked(x + dx, y + dy)) hits++;
    }
    return hits / (SAMPLES * SAMPLES);
  }

  for (let i = 0; i < size * size; i++) {
    const x = (i % size) + 0.5 - size / 2;
    const y = size / 2 - Math.floor(i / size) - 0.5;
    const code = dither(fromLight(background + (ink - background) * covered(x, y)) + 1e-9, roll);
    pixels.fill(code, 4 * i, 4 * i + 3);
    pixels[4 * i + 3] = 255;
  }
  return { pixels, size };
}

/** The gray around a circle is a whole step of the screen, so that it meets the page without an edge. */
export const CIRCLE = { gray: 142, contrast: 0.85, waves: 8 };

interface Circle {
  /** All in pixels, and none has to be whole. `bend` is how far the line swings in and out. */
  radius: number;
  bend: number;
  thickness: number;
  /** Turns the waves, in radians. */
  turn: number;
  roll: Roll;
}

/**
 * A soft circle whose line swings in and out eight times around. The eye notices swings many times smaller than a
 * pixel, so every pixel gets its exact share of light. Dark edges make up for the bright line: a bent circle is no
 * brighter than a round one, and only its shape can give it away.
 */
export function drawCircle({ radius, bend, thickness, turn, roll }: Circle): { pixels: Uint8ClampedArray<ArrayBuffer>; size: number } {
  const size = 2 * Math.ceil(radius + Math.abs(bend) + 4 * thickness);
  const background = toLight(CIRCLE.gray);
  const pixels = new Uint8ClampedArray(4 * size * size);
  for (let i = 0; i < size * size; i++) {
    const x = (i % size) + 0.5 - size / 2;
    const y = size / 2 - Math.floor(i / size) - 0.5;
    const line = radius + bend * Math.cos(CIRCLE.waves * Math.atan2(y, x) + turn);
    const off = ((Math.hypot(x, y) - line) / thickness) ** 2;
    const light = background * (1 + CIRCLE.contrast * (1 - 4 * off + (4 / 3) * off * off) * Math.exp(-off));
    const code = dither(fromLight(light) + 1e-9, roll);
    pixels.fill(code, 4 * i, 4 * i + 3);
    pixels[4 * i + 3] = 255;
  }
  return { pixels, size };
}

/** Three lines side by side, a bright one between two dark ones, and how long they are for their width. */
export const BARS = { gray: 188, length: 12 };

interface Bars {
  /** Half the width of the bright line, and the whole width of a dark one. In pixels, and it needn't be whole. */
  width: number;
  /** In degrees up from the horizontal. */
  angle: number;
  roll: Roll;
}

/** Bright and dark cancel out exactly. Sharp eyes see lines, and to a blurred eye there is only the gray around them. */
export function drawBars({ width, angle, roll }: Bars): { pixels: Uint8ClampedArray<ArrayBuffer>; size: number } {
  const half = (BARS.length * width) / 2;
  const size = 2 * Math.ceil(half + 2);
  const background = toLight(BARS.gray);
  const strength = Math.min(background, 1 - background);
  const [cos, sin] = [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180)];
  const pixels = new Uint8ClampedArray(4 * size * size);

  function lightAt(x: number, y: number): number {
    const along = Math.abs(x * cos + y * sin);
    const across = Math.abs(y * cos - x * sin);
    if (across > 2 * width || along > half) return 0;
    // The ends fade out, so that they don't give the lines away when their middle has vanished.
    return (across < width ? 1 : -1) * Math.min(1, (half - along) / width);
  }

  for (let i = 0; i < size * size; i++) {
    const x = (i % size) + 0.5 - size / 2;
    const y = size / 2 - Math.floor(i / size) - 0.5;
    let light = 0;
    if (Math.abs(y * cos - x * sin) < 2 * width + 1 && Math.abs(x * cos + y * sin) < half + 1) {
      for (let k = 0; k < SAMPLES * SAMPLES; k++) light += lightAt(x + ((k % SAMPLES) + 0.5) / SAMPLES - 0.5, y + (Math.floor(k / SAMPLES) + 0.5) / SAMPLES - 0.5);
    }
    const code = light ? dither(fromLight(background + (strength * light) / (SAMPLES * SAMPLES)) + 1e-9, roll) : BARS.gray;
    pixels.fill(code, 4 * i, 4 * i + 3);
    pixels[4 * i + 3] = 255;
  }
  return { pixels, size };
}

export interface Dot {
  /** Positions run from -0.5 to 0.5 across the plate, y up. */
  x: number;
  y: number;
  radius: number;
  rgb: number[];
  inRing: boolean;
}

/** The proportions of the ring in the Cambridge Colour Test, on a plate one unit wide. */
const PLATE = { outer: 0.34, inner: 0.173, gap: 0.157 };
const RADII = [0.02, 0.016, 0.0125, 0.01, 0.0075];
const TRIES = 3000;

/** Dots of random size and brightness. Those in the ring lean toward one color, and only that color shows the ring. */
export function makePlate({ axis, step, direction, roll }: { axis: Axis; step: number; direction: number; roll: Roll }): Dot[] {
  const dots: Dot[] = [];
  const angle = angleOf(direction);
  const tint = Math.min(step, reach(axis));
  for (const radius of RADII) {
    for (let i = 0; i < TRIES; i++) {
      const [x, y] = [roll() - 0.5, roll() - 0.5];
      const r = Math.hypot(x, y);
      if (r + radius > 0.5 || dots.some((dot) => Math.hypot(dot.x - x, dot.y - y) < dot.radius + radius + 0.0015)) continue;
      const open = x * Math.cos(angle) + y * Math.sin(angle) > 0 && Math.abs(y * Math.cos(angle) - x * Math.sin(angle)) < PLATE.gap / 2;
      const inRing = r > PLATE.inner && r < PLATE.outer && !open;
      const brightness = DOTS.darkest + (DOTS.brightest - DOTS.darkest) * roll();
      const rgb = shade(axis, inRing ? tint : 0, brightness).map((light) => dither(fromLight(light), roll));
      dots.push({ x, y, radius, rgb, inRing });
    }
  }
  return dots;
}
