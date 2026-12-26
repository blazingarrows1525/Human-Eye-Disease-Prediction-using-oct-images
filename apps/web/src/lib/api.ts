import { API_BASE_URL } from "./content";

export interface Reading {
  model_id: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  /** True when wet AMD or diabetic swelling is likely enough to deserve a prompt check, whatever came first. */
  referral_alert: boolean;
  ood: { is_ood: boolean; reasons: string[] };
  /** The part of the picture that the model read: left, top, right and bottom, from 0 to 1. */
  crop?: [number, number, number, number];
  gradcam_overlay_data_url: string | null;
}

/** An error whose message is written for the visitor. */
export class ReaderError extends Error {}

const MAX_UPLOAD_BYTES = 4_000_000; // the API's host refuses requests over 4.5 MB
const MAX_SIDE = 2400;

const EXPLANATIONS: Record<number, string> = {
  413: "This file is too large for the reader. Export it at under 4 MB and try again.",
  503: "The reader is still starting up. Try again in a minute.",
  504: "The reader took too long to start. Try again, it should be quicker now.",
};

/** The API sleeps when nobody uses it. Waking it as the page opens hides most of the wait. */
export function wakeReader(): void {
  fetch(`${API_BASE_URL}/v1/health`, { cache: "no-store" }).catch(() => {});
}

async function shrinkIfTooLarge(file: Blob): Promise<Blob> {
  if (file.size <= MAX_UPLOAD_BYTES) return file;
  const picture = await createImageBitmap(file).catch(() => null);
  if (!picture) throw new ReaderError("This file is over 4 MB and your browser can’t shrink it. Save it as a JPEG or PNG and try again.");
  const scale = Math.min(1, MAX_SIDE / Math.max(picture.width, picture.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(picture.width * scale);
  canvas.height = Math.round(picture.height * scale);
  canvas.getContext("2d")?.drawImage(picture, 0, 0, canvas.width, canvas.height);
  const smaller = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.92));
  if (!smaller) throw new ReaderError("Your browser couldn’t shrink this file. Export it at under 4 MB and try again.");
  return smaller;
}

async function post(path: string, body: BodyInit, signal?: AbortSignal, headers?: HeadersInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { method: "POST", body, signal, headers });
  } catch {
    // The host's firewall allows 60 scans in ten minutes per network, and browsers can't read its refusal.
    throw new ReaderError(
      "The reader can’t be reached. Check your connection and try again. If many scans were just read from your network, wait ten minutes.",
    );
  }
  if (response.ok) return response;
  const reply = await response.json().catch(() => null);
  throw new ReaderError(
    typeof reply?.detail === "string"
      ? reply.detail
      : (EXPLANATIONS[response.status] ?? "The reader couldn’t finish. Try again in a minute."),
  );
}

export async function readScan(file: Blob, signal: AbortSignal): Promise<Reading> {
  const form = new FormData();
  form.append("file", await shrinkIfTooLarge(file), "scan");
  return (await (await post("/v1/analyze?include_gradcam=true", form, signal)).json()) as Reading;
}

export async function makeReport(report: {
  case_label: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  unsure: boolean;
  model_id: string;
}): Promise<Blob> {
  return (await post("/v1/report/pdf", JSON.stringify(report), undefined, { "Content-Type": "application/json" })).blob();
}
