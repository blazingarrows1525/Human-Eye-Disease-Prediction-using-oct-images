/** Exact amounts of light and color, on a screen that follows the sRGB standard. Light runs from 0 to 1. */

export const toLight = (code: number) => {
  const c = code / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};

/** The screen code for an amount of light. It is rarely a whole number: see dither() in draw.ts. */
export const fromLight = (light: number) => 255 * (light <= 0.0031308 ? 12.92 * light : 1.055 * light ** (1 / 2.4) - 0.055);

/** The gray of the Cambridge Colour Test, in CIE 1976 u′v′. */
export const NEUTRAL = { u: 0.1977, v: 0.4689 };

/**
 * People who lack one kind of cone can't tell apart colors on a line through one of these points. `limit` is the largest
 * step from gray that young adults with normal color vision need (Regan, Reffin and Mollon, 1994; Paramei and Oakley, 2014).
 */
export const CONFUSION = {
  protan: { u: 0.6579, v: 0.5013, limit: 0.01 },
  deutan: { u: -1.2174, v: 0.7826, limit: 0.01 },
  tritan: { u: 0.2573, v: 0, limit: 0.015 },
};
export type Axis = keyof typeof CONFUSION;

/** The darkest and brightest dots. Dots differ in brightness so that brightness can't give the ring away. */
export const DOTS = { darkest: 0.09, brightest: 0.16 };

/** Linear red, green and blue for a color this far from gray along a confusion line, at the given brightness. */
export function shade(axis: Axis, step: number, brightness: number): [number, number, number] {
  const line = CONFUSION[axis];
  const [du, dv] = [line.u - NEUTRAL.u, line.v - NEUTRAL.v];
  const length = Math.hypot(du, dv);
  const u = NEUTRAL.u + (step * du) / length;
  const v = NEUTRAL.v + (step * dv) / length;
  const x = (brightness * 9 * u) / (4 * v);
  const z = (brightness * (12 - 3 * u - 20 * v)) / (4 * v);
  return [
    3.2404542 * x - 1.5371385 * brightness - 0.4985314 * z,
    -0.969266 * x + 1.8760108 * brightness + 0.041556 * z,
    0.0556434 * x - 0.2040259 * brightness + 1.0572252 * z,
  ];
}

/** The largest step every dot can take before the screen runs out of color. */
export function reach(axis: Axis): number {
  let step = 0;
  const fits = (s: number) => [DOTS.darkest, DOTS.brightest].every((b) => shade(axis, s, b).every((c) => c >= 0 && c <= 1));
  while (step < 0.11 && fits(step + 0.001)) step += 0.001;
  return step;
}
