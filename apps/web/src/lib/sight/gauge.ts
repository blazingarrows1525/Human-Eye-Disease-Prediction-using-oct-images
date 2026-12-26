/** Follows how far somebody sits by how far apart their eyes look to the camera. */

interface Landmark {
  /** Shares of the picture's width and height. `z` is depth, on the scale of `x`. */
  x: number;
  y: number;
  z: number;
}

/** The middles of both irises among the 478 points MediaPipe finds in a face. */
const IRISES = [468, 473];
const TO_SETTLE = 12;
const RECENT = 5;
/** A reading older than this, in milliseconds, says nothing about now. */
const STALE = 1500;

/** The distance between both irises, in pixels. Depth is part of it, so turning the head changes little. */
export function eyeSpan(face: Landmark[] | undefined, width: number, height: number): number | null {
  if (!face || face.length <= IRISES[1]) return null;
  const [a, b] = IRISES.map((i) => face[i]);
  return Math.hypot((a.x - b.x) * width, (a.y - b.y) * height, (a.z - b.z) * width);
}

const middle = (numbers: number[]) => [...numbers].sort((a, b) => a - b)[Math.floor(numbers.length / 2)];

/** Somebody has to sit at a known distance at first. From then on, eyes twice as far apart are half as far away. */
export function startGauge(knownDistance: number) {
  const first: number[] = [];
  let recent: number[] = [];
  let seen = -Infinity;

  return {
    see(span: number | null, now: number) {
      if (!span) return;
      if (now - seen > STALE) recent = [];
      seen = now;
      if (first.length < TO_SETTLE) first.push(span);
      recent = [...recent, span].slice(-RECENT);
    },
    /** In the unit of the known distance, or null while there is no telling. */
    distance(now: number): number | null {
      if (first.length < TO_SETTLE || recent.length < RECENT || now - seen > STALE) return null;
      return (knownDistance * middle(first)) / middle(recent);
    },
  };
}
