import auditBaselineJson from "@/data/audit_baseline.json";
import conditionsJson from "@/data/conditions.json";
import modelCatalogJson from "@/data/model_catalog.json";
import v2BenchmarksJson from "@/data/v2_benchmarks.json";

export interface RetinalLayer {
  id: string;
  name: string;
  depth_um: number;
  thickness_um: number;
  color: string;
  description: string;
}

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
  sample_image: string;
  summary: string;
  oct_hallmarks: string[];
  guidance: {
    clinical_pathway: string[];
    monitoring: string[];
    lifestyle: string[];
  };
  references: ConditionReference[];
}

export interface ModelCatalogEntry {
  id: string;
  tier: string;
  family: string;
  timm_name: string;
  params_m: number;
  resolution: number;
  local_rtx3060: string;
  recommended_gpu: string;
  status: string;
  role: string;
}

export const GLOBAL_DISCLAIMER: string = conditionsJson.global_disclaimer;
export const RETINAL_LAYERS: RetinalLayer[] = conditionsJson.retinal_layers;
export const CONDITIONS: ClinicalCondition[] = conditionsJson.conditions as ClinicalCondition[];
export const PRIMARY_CONDITIONS: ClinicalCondition[] = CONDITIONS.filter(
  (c) => c.dataset_group === "primary-4class",
);
export const AUDIT_BASELINE = auditBaselineJson;
export const V2_BENCHMARKS = v2BenchmarksJson;
export const MODEL_CATALOG: ModelCatalogEntry[] = modelCatalogJson.models;
export const HARDWARE_NOTE: string = modelCatalogJson.hardware_note;

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export function getConditionByCode(code: string): ClinicalCondition | undefined {
  return CONDITIONS.find((c) => c.code.toUpperCase() === code.toUpperCase());
}
