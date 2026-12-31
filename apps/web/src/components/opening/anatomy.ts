import { TALL, WIDE, type Place } from "./places.ts";

export type Axis = "wide" | "tall";
/** On wide screens the opened eye lies on its side, on upright ones it looks up. */
export const VIEWS = { wide: WIDE, tall: TALL } as const;
export type Part = keyof typeof WIDE.parts;

/**
 * How far each part moves along the axis of the eye, in millimeters, from the one farthest back to the one in front.
 * This is also the order in which they cover each other. "near" is the wall of the sclera on our side, which covers what
 * is still inside, and the stopper keeps the pupil black for as long as the eye is shut.
 */
export const GAPS: Record<Part, number> = {
  sclera: -56, choroid: -37.5, pigment: -30, retina: -22.5, vitreous: -4.5, near: -56, lens: 6.5, ciliary: 24.5, stopper: 36.5, iris: 36.5, front: 52, cornea: 63,
};
export const PARTS = Object.keys(GAPS) as Part[];

export interface Name {
  name: string;
  does: string;
  part: Part;
  /** Where the line starts, on each kind of screen: a side of the part, or a place on it in millimeters. */
  wide: "above" | "below" | readonly ["above" | "below" | "right", number, number];
  tall: number | readonly ["below", number, number];
}

/** From the front to the back. On upright screens the number says how far down the part its line starts. */
export const NAMES: Name[] = [
  { name: "Cornea", does: "the clear window", part: "cornea", wide: "below", tall: 0.5 },
  { name: "Conjunctiva", does: "thin outer skin", part: "front", wide: "above", tall: 0.55 },
  { name: "Iris", does: "opens and closes", part: "iris", wide: "below", tall: 0.72 },
  { name: "Ciliary body", does: "shapes the lens", part: "ciliary", wide: "above", tall: 0.6 },
  { name: "Lens", does: "focuses the light", part: "lens", wide: "below", tall: 0.6 },
  { name: "Vitreous", does: "clear gel", part: "vitreous", wide: "above", tall: 0.4 },
  { name: "Retina", does: "senses the light", part: "retina", wide: "below", tall: 0.5 },
  { name: "Pigment layer", does: "feeds the retina", part: "pigment", wide: "above", tall: 0.72 },
  { name: "Choroid", does: "brings the blood", part: "choroid", wide: ["below", 3.5, 10.2], tall: 0.8 },
  { name: "Sclera", does: "the white shell", part: "sclera", wide: ["below", 1.5, 11.6], tall: 0.36 },
  { name: "Eye muscles", does: "turn the eye", part: "sclera", wide: ["below", 13.5, 6], tall: 0.68 },
  { name: "Optic nerve", does: "to the brain", part: "sclera", wide: ["right", 11.6, -4.1], tall: ["below", -6.2, 13] },
];

/** Where a part lies once the eye is open, in millimeters on the screen. */
export function opened(axis: Axis, part: Part): Place {
  const { away, parts } = VIEWS[axis];
  const [x, y, width, height] = parts[part];
  return [x + GAPS[part] * away[0], y + GAPS[part] * away[1], width, height];
}

/** The whole row, from edge to edge. */
export function row(axis: Axis) {
  const all = PARTS.map((part) => opened(axis, part));
  return {
    left: Math.min(...all.map(([x]) => x)),
    right: Math.max(...all.map(([x, , width]) => x + width)),
    top: Math.min(...all.map(([, y]) => y)),
    bottom: Math.max(...all.map(([, y, , height]) => y + height)),
  };
}
