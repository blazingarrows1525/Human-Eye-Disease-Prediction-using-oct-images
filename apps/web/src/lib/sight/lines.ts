/**
 * Astigmatism blurs lines of one direction more than others. In a fan of equal lines, one then looks darker. The fan is
 * turned at random between rounds, so a real difference comes back in the same direction and a guess doesn't.
 */

/** The lines in the fan, spread over half a circle. */
export const SPOKES = 12;
export const ROUNDS = 3;
const SAME = 0.93;

export interface LinesAnswer {
  astigmatism: boolean;
  /** The direction that stays sharp, in degrees up from the horizontal. */
  axis: number | null;
}

/** `picks` are the directions chosen in each round, in degrees, or null where all lines looked alike. */
export function judgeLines(picks: (number | null)[]): LinesAnswer {
  const chosen = picks.filter((pick) => pick !== null);
  if (chosen.length < ROUNDS) return { astigmatism: false, axis: null };
  // A line at 179 degrees is almost the one at 0, so average on a circle that goes around once in 180.
  const [x, y] = [Math.cos, Math.sin].map((part) => chosen.reduce((sum, pick) => sum + part((pick * Math.PI) / 90), 0) / chosen.length);
  if (Math.hypot(x, y) < SAME) return { astigmatism: false, axis: null };
  const direction = (Math.atan2(y, x) * 90) / Math.PI;
  return { astigmatism: true, axis: ((Math.round(direction / 15) * 15 + 180) % 180) };
}
