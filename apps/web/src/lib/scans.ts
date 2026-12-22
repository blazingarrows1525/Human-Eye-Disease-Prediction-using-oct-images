import data from "@/data/scans.json";

export interface ScanPin {
  /** Percentages of the picture, from its top left corner. */
  x: number;
  y: number;
  text: string;
  side: "above" | "below";
}

export interface SiteScan {
  id: string;
  name: string;
  /** A class code when the model has a name for the disease, or the disease itself when it doesn't. */
  truth: string;
  alt: string;
  note: string;
  /** The untouched original, which is what gets sent to the reader. */
  src: string;
  /** The retina, cropped out of the empty black around it. */
  view: string;
  thumb: string;
  heat: string;
  width: number;
  height: number;
  /** What the model said, recorded by ml/site_scans.py from the same engine the API runs. */
  answer: { code: string; confidence: number; unsure: boolean };
  pins: ScanPin[];
}

interface Words {
  name: string;
  truth: string;
  alt: string;
  note?: string;
  /** Pins as percentages of the original scan: x, y, text, side. */
  pins?: [number, number, string, "above" | "below"][];
}

type ScanId = keyof typeof data.scans;

const WORDS: Record<ScanId, Words> = {
  normal: {
    name: "Normal",
    truth: "NORMAL",
    alt: "OCT scan of a healthy retina: thin, even layers with a dip in the middle and a smooth bright line underneath",
    pins: [
      [50, 33, "Fovea, your sharpest sight", "above"],
      [20, 41, "RPE, a smooth bright line", "below"],
    ],
  },
  cnv: {
    name: "Wet AMD",
    truth: "CNV",
    alt: "OCT scan of wet AMD: a dark pocket with a bright, lumpy roof has pushed the retina up beside the fovea",
    pins: [
      [53, 40, "The RPE, lifted from below", "above"],
      [62.5, 44, "Fluid", "below"],
    ],
  },
  dme: {
    name: "Diabetic swelling",
    truth: "DME",
    alt: "OCT scan of diabetic macular edema: dark pockets of fluid have swollen the fovea from a dip into a hill",
    pins: [
      [48.5, 26.5, "The dip has become a hill", "above"],
      [53.5, 43, "Pockets of fluid", "below"],
    ],
  },
  drusen: {
    name: "Drusen",
    truth: "DRUSEN",
    alt: "OCT scan of drusen: the bright line under the retina is bumpy along most of its length",
    pins: [
      [47, 37, "The fovea keeps its shape", "above"],
      [26.8, 43.5, "Drusen, bumps under the RPE", "below"],
    ],
  },
  "macular-hole": {
    name: "Macular hole",
    truth: "Macular hole",
    alt: "OCT scan of a macular hole: a gap runs straight through the middle of the retina, with swollen edges",
    pins: [
      [48, 40, "The hole", "above"],
      [54, 44, "Fluid in the edges", "below"],
    ],
  },
  membrane: {
    name: "Epiretinal membrane",
    truth: "Epiretinal membrane",
    alt: "OCT scan of an epiretinal membrane: a bright thread lies on top of a retina that has lost its central dip",
    pins: [
      [38, 34.5, "The membrane", "above"],
      [50, 55, "Pulled thick and flat", "below"],
    ],
  },
  "vein-occlusion": {
    name: "Vein occlusion",
    truth: "Retinal vein occlusion",
    alt: "OCT scan of a retinal vein occlusion: the left half is swollen with fluid and the right half looks normal",
    pins: [
      [21, 57, "Swollen with fluid", "below"],
      [75, 57, "This half is unaffected", "above"],
    ],
  },
  "drusen-second-scanner": {
    name: "Drusen, other scanner",
    truth: "DRUSEN",
    alt: "OCT scan from another brand of scanner, with small bumps along the bright line under the retina",
  },
  "normal-second-scanner": {
    name: "Normal, other scanner",
    truth: "NORMAL",
    alt: "OCT scan of a healthy retina from another brand of scanner",
  },
  "spot-domes": {
    name: "Drusen",
    truth: "DRUSEN",
    alt: "OCT scan of a retina with a dip in the middle",
    note: "Smooth domes push up the bright line under the retina. They are deposits called drusen.",
    pins: [[56.5, 46.5, "Drusen", "above"]],
  },
  "spot-even": {
    name: "Normal",
    truth: "NORMAL",
    alt: "OCT scan of a retina with a dip in the middle",
    note: "Even layers, a clean dip in the middle and one smooth bright line underneath.",
  },
  "spot-mound": {
    name: "Wet AMD",
    truth: "CNV",
    alt: "OCT scan of a retina that slopes down to the right",
    note: "The bright mound is new blood vessels and what has leaked from them, sitting where nothing should be.",
    pins: [[46, 40, "New vessels and leakage", "above"]],
  },
  "spot-tiny": {
    name: "Drusen",
    truth: "DRUSEN",
    alt: "OCT scan of a thin retina with a shallow dip in the middle",
    note: "Easy to miss. The bright line has a few tiny bumps just right of the middle.",
    pins: [
      [59.2, 37, "Here", "below"],
      [65.8, 36.6, "and here", "above"],
    ],
  },
  "spot-nerve": {
    name: "Normal",
    truth: "NORMAL",
    alt: "OCT scan of a thin retina that ends at the right edge",
    note: "The layers stop on the right at the optic nerve, which is exactly where they should.",
  },
  "spot-barely": {
    name: "Drusen",
    truth: "DRUSEN",
    alt: "OCT scan of a retina with a deep dip in the middle",
    note: "This one is labeled early drusen, but there is very little to see.",
  },
};

function scan(id: ScanId): SiteScan {
  const { box, ...picture } = data.scans[id];
  const { pins = [], note = "", ...words } = WORDS[id];
  const [left, top, right, bottom] = box;
  return {
    id,
    note,
    ...words,
    ...picture,
    pins: pins.map(([x, y, text, side]) => ({
      x: (x - left * 100) / (right - left),
      y: (y - top * 100) / (bottom - top),
      text,
      side,
    })),
  };
}

export const SAMPLES: SiteScan[] = [
  "drusen",
  "cnv",
  "dme",
  "normal",
  "drusen-second-scanner",
  "normal-second-scanner",
  "macular-hole",
  "membrane",
].map((id) => scan(id as ScanId));

export const SPOT_IT: SiteScan[] = ["spot-domes", "spot-even", "spot-mound", "spot-tiny", "spot-nerve", "spot-barely"].map((id) =>
  scan(id as ScanId),
);

/** The picture for each condition in conditions.json that has a real, openly licensed one. */
export const CONDITION_SCANS: Record<string, SiteScan | undefined> = {
  NORMAL: scan("normal"),
  CNV: scan("cnv"),
  DME: scan("dme"),
  DRUSEN: scan("drusen"),
  MH: scan("macular-hole"),
  ERM: scan("membrane"),
  RVO: scan("vein-occlusion"),
};
