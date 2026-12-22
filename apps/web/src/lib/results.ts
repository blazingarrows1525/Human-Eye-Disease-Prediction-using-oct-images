import data from "@/data/results.json";
import missedScans from "@/data/scans.json";

/** A row per true label: the four classes, any other disease, unclear labels. A column per answer, "not sure" last. */
interface Counts {
  scans: number;
  first_guess_right: number;
  answers: number[][];
}

const NORMAL = data.classes.indexOf("NORMAL");
const EXTRA = data.classes.length;
const sum = (numbers: number[]) => numbers.reduce((total, n) => total + n, 0);

export function tally({ scans, answers }: Counts) {
  const named = answers.slice(0, EXTRA);
  const sick = answers.filter((_, row) => row !== NORMAL);
  const healthy = answers[NORMAL];
  return {
    scans,
    /** Scans whose label is one of the model's four answers, so it could have been right. */
    named: sum(named.flat()),
    right: sum(named.map((row, i) => row[i])),
    unsure: sum(named.map((row) => row[EXTRA])),
    sick: sum(sick.flat()),
    sickMissed: sum(sick.map((row) => row[NORMAL])),
    sickUnsure: sum(sick.map((row) => row[EXTRA])),
    healthy: sum(healthy),
    healthyUnsure: healthy[EXTRA],
    healthyFlagged: sum(healthy) - healthy[NORMAL] - healthy[EXTRA],
  };
}

const TESTS_IN_WORDS: Record<string, { scanner: string; training: string }> = {
  kermany: { scanner: "Heidelberg scanner", training: "The brand it learned most from" },
  octdl: { scanner: "Optovue scanner", training: "A small part of its training" },
  octid: { scanner: "Zeiss scanner", training: "Never seen in training" },
};

export const TESTS = data.tests.map((test) => ({ ...test, ...TESTS_IN_WORDS[test.id] }));
export const UPLOAD_TESTS = data.uploads;
export const FINDINGS: Record<string, Counts> = data.findings;
export const ANSWERS = data.classes;
export const MIN_CONFIDENCE = data.min_confidence;
export const MISSED = missedScans.missed;

const FINDING_NAMES: Record<string, string> = {
  DRUSEN: "Drusen",
  CNV: "Wet AMD",
  DME: "Diabetic swelling",
  "VID:MH": "Macular hole",
  "AMD:MNV_suspected": "Suspected wet AMD",
  "DME:DRIL": "Diabetic retinal damage",
  "ERM:ERM": "Epiretinal membrane",
  MH: "Macular hole",
  CSR: "Central serous retinopathy",
  DR: "Diabetic retinopathy",
  AMD: "Macular degeneration",
};

export function findingName(code: string): string {
  if (code.startsWith("RAO")) return "Retinal artery occlusion";
  if (code.startsWith("RVO")) return "Retinal vein occlusion";
  return FINDING_NAMES[code] ?? code;
}
