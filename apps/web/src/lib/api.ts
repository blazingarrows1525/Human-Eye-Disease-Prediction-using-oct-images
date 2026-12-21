import { API_BASE_URL } from "./content";

export interface ApiHealth {
  status: string;
  service: string;
  version: string;
  environment: string;
  cuda_available: boolean;
  gpu_name: string | null;
  model_loaded: boolean;
  active_model_id: string | null;
  disclaimer: string;
}

export interface ImageQualityReport {
  mean_luminance: number;
  contrast_std: number;
  dark_background_ratio: number;
  color_saturation_spread: number;
  likely_grayscale_oct: boolean;
  warnings: string[];
}

export interface InspectResponse {
  request_id: string;
  format: string;
  mode: string;
  width: number;
  height: number;
  size_bytes: number;
  quality: ImageQualityReport;
  disclaimer: string;
}

export interface PredictionResponse {
  request_id: string;
  model_id: string;
  runtime: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  temperature: number;
  urgency: string;
  referral_alert: boolean;
  ood: {
    is_ood: boolean;
    reasons: string[];
    energy_score: number | null;
    entropy: number | null;
    mahalanobis_distance: number | null;
  };
  gradcam_overlay_data_url: string | null;
  image_metadata: {
    format: string;
    width: number;
    height: number;
    size_bytes: number;
    quality: ImageQualityReport;
  };
  inference_ms: number;
  disclaimer: string;
}

export async function fetchApiHealth(): Promise<ApiHealth | null> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    const res = await fetch(`${API_BASE_URL}/v1/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!res.ok) return null;
    return (await res.json()) as ApiHealth;
  } catch {
    return null;
  }
}

export async function inspectScan(file: File): Promise<InspectResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE_URL}/v1/inspect`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: "Validation failed." }));
    throw new Error(typeof body.detail === "string" ? body.detail : "Image inspection failed.");
  }
  return (await res.json()) as InspectResponse;
}

export type AnalyzeResult =
  | { ok: true; data: PredictionResponse }
  | { ok: false; code: "MODEL_NOT_TRAINED" | "OFFLINE" | "ERROR"; message: string };

export async function analyzeScan(file: File): Promise<AnalyzeResult> {
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_BASE_URL}/v1/analyze?include_gradcam=true`, {
      method: "POST",
      body: form,
    });
    if (res.ok) {
      return { ok: true, data: (await res.json()) as PredictionResponse };
    }
    const body = await res.json().catch(() => null);
    if (res.status === 503 && body?.detail?.code === "MODEL_NOT_TRAINED") {
      return { ok: false, code: "MODEL_NOT_TRAINED", message: body.detail.message };
    }
    const msg =
      typeof body?.detail === "string"
        ? body.detail
        : body?.detail?.message || `API returned HTTP ${res.status}.`;
    return { ok: false, code: "ERROR", message: msg };
  } catch {
    return {
      ok: false,
      code: "OFFLINE",
      message: "FastAPI inference service is unreachable. Start it on port 8000 or explore the interactive demo previews.",
    };
  }
}

export async function downloadPdfReport(payload: {
  case_label: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  model_id: string;
  is_demo_preview: boolean;
  notes?: string;
}): Promise<Blob> {
  const res = await fetch(`${API_BASE_URL}/v1/report/pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error("PDF generation endpoint unavailable. Ensure FastAPI is running.");
  }
  return res.blob();
}
