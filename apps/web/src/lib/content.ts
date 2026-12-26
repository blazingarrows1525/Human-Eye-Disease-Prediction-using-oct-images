import conditionsJson from "@/data/conditions.json";

export interface ConditionReference {
  title: string;
  source: string;
}

export interface ClinicalCondition {
  code: string;
  name: string;
  short_name: string;
  dataset_group: string;
  datasets: string[];
  urgency: "routine" | "monitor" | "prompt" | "urgent";
  urgency_label: string;
  accent_hex: string;
  affected_layers: string[];
  summary: string;
  /** The same thing in everyday words: what it is, what you'd notice and what to do. */
  plain: { what: string; notice: string; next: string };
  oct_hallmarks: string[];
  guidance: {
    clinical_pathway: string[];
    monitoring: string[];
    lifestyle: string[];
  };
  references: ConditionReference[];
}

export const GLOBAL_DISCLAIMER: string = conditionsJson.global_disclaimer;
export const CONDITIONS: ClinicalCondition[] = conditionsJson.conditions as ClinicalCondition[];

/** The model answers with dataset codes. These are the words people see. */
export const CLASS_NAMES: Record<string, string> = {
  CNV: "Wet AMD",
  DME: "Diabetic swelling",
  DRUSEN: "Drusen",
  NORMAL: "Normal",
};

/** "Wet AMD" as it reads in the middle of a sentence. */
export const inSentence = (name: string) => name.charAt(0).toLowerCase() + name.slice(1);

export const percent = (share: number, digits = 0) => `${(100 * share).toFixed(digits)}%`;

export const PAGES = [
  { href: "/studio", label: "Read a scan" },
  { href: "/eye-test", label: "Eye test" },
  { href: "/atlas", label: "Conditions" },
  { href: "/benchmarks", label: "Results" },
  { href: "/research", label: "How it works" },
];

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export function getConditionByCode(code: string): ClinicalCondition | undefined {
  return CONDITIONS.find((c) => c.code.toUpperCase() === code.toUpperCase());
}
