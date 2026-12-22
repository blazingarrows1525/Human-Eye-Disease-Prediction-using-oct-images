import { FOCAL, SLICE_HALF_WIDTH, SLICE_HEIGHT } from "./shader";

export type Point = readonly [number, number, number];

/** Everything the scene needs to know about one moment of the scroll. */
export interface View {
  centre: [number, number];
  zoom: number;
  dive: number;
  eyeOn: number;
  retinaOn: number;
  elevation: number;
  distance: number;
  lookY: number;
  ambient: number;
  spot: number;
  sweep: number;
  sweepOn: number;
  rise: number;
  floor: number;
}

export function ease(from: number, to: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const degrees = (d: number) => (d * Math.PI) / 180;

/** Scroll progress (0 to 1) and screen shape in, camera and lighting out. Distances are in half-heights of the screen. */
export function viewAt(p: number, aspect: number): View {
  const wide = aspect > 1;
  const dive = ease(0.09, 0.28, p);
  const startZoom = wide ? 1.04 : Math.min(0.72, aspect * 1.3);
  const settle = ease(0.05, 0.2, p);
  const orbit = ease(0.59, 0.77, p);
  const front = ease(0.78, 0.89, p);
  const above = Math.max(1.55, (0.8 * FOCAL) / aspect) + 1.1 * (1 - ease(0.28, 0.46, p));
  const beside = Math.max(1.36, (0.72 * FOCAL) / aspect);
  const facing = (SLICE_HALF_WIDTH * (wide ? 1.02 : 0.62) * FOCAL) / aspect;
  return {
    centre: [mix(wide ? aspect * 0.42 : aspect * 0.12, 0, settle), mix(wide ? 0 : 0.36, 0, settle)],
    zoom: startZoom * Math.exp(dive * dive * Math.log(15 / startZoom)),
    dive,
    eyeOn: 1 - ease(0.255, 0.29, p),
    retinaOn: ease(0.28, 0.36, p),
    elevation: mix(mix(degrees(90), degrees(27), orbit), degrees(1.5), front),
    distance: mix(mix(above, beside, orbit), facing, front),
    lookY: mix(mix(0, 0.1, orbit), SLICE_HEIGHT * (wide ? 0.42 : 0.2), front),
    ambient: mix(0.06, 0.5, ease(0.54, 0.68, p)),
    spot: 1 - 0.75 * ease(0.56, 0.7, p),
    sweep: mix(-0.95, 0, ease(0.53, 0.61, p)),
    sweepOn: ease(0.53, 0.55, p) * (1 - ease(0.74, 0.82, p)),
    rise: ease(0.61, 0.77, p),
    floor: 1 - ease(0.78, 0.86, p),
  };
}

/** Where a point of the retina scene lands on the stage, as fractions of its width and height. */
export function project([x, y, z]: Point, view: View, aspect: number): [number, number] {
  const c = Math.cos(view.elevation);
  const s = Math.sin(view.elevation);
  const dy = y - view.lookY - s * view.distance;
  const dz = z - c * view.distance;
  const depth = -(dy * s + dz * c);
  return [0.5 + (0.5 * FOCAL * x) / depth / aspect, 0.5 - (0.5 * FOCAL * (dy * c - dz * s)) / depth];
}

/** A spot on the OCT slice, given as fractions from the left and top of the scan. */
export function onSlice(u: number, v: number): Point {
  return [(2 * u - 1) * SLICE_HALF_WIDTH, (1 - v) * SLICE_HEIGHT, 0];
}
