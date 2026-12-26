import conditions from "@/data/conditions.json";

/** The block is this many times taller than life, or it would be as thin as a sheet of card. */
export const TALLER = 4;

const thickness = (...ids: string[]) => conditions.retinal_layers.reduce((total, layer) => total + (ids.includes(layer.id) ? layer.thickness_um : 0), 0);

/** From the inside of the eye outward. Thickness is in micrometers, away from the center of sight. */
export const LAYERS = [
  { name: "Nerve fibers", thickness: thickness("ILM", "RNFL") },
  { name: "Ganglion cells", thickness: thickness("GCL", "IPL") },
  { name: "Relay cells", thickness: thickness("INL") },
  { name: "Connections", thickness: thickness("OPL") },
  { name: "Light-sensing cells", thickness: thickness("ONL", "EZ") },
  { name: "Pigment layer", thickness: thickness("RPE") },
  { name: "Blood vessels", thickness: thickness("CHOROID") },
];

/** Height of a layer's middle above the membrane that the pigment layer stands on. */
export function middleOf(index: number): number {
  const base = LAYERS.length - 1;
  if (index === base) return -LAYERS[base].thickness / 2;
  const below = LAYERS.slice(index + 1, base).reduce((total, layer) => total + layer.thickness, 0);
  return below + LAYERS[index].thickness / 2;
}
