"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Columns2,
  Download,
  FileText,
  Grid3x3,
  Image as ImageIcon,
  Layers,
  ShieldAlert,
  Sliders,
  Upload,
} from "lucide-react";
import {
  analyzeScan,
  downloadPdfReport,
  inspectScan,
  type AnalyzeResult,
  type InspectResponse,
} from "@/lib/api";
import {
  getConditionByCode,
  GLOBAL_DISCLAIMER,
  PRIMARY_CONDITIONS,
} from "@/lib/content";
import {
  OctTopography3D,
  type TopographyPalette,
} from "@/components/three/OctTopography3D";

const DEMO_PROBABILITIES: Record<string, Record<string, number>> = {
  CNV: { CNV: 0.88, DRUSEN: 0.08, DME: 0.03, NORMAL: 0.01 },
  DME: { DME: 0.85, NORMAL: 0.08, CNV: 0.05, DRUSEN: 0.02 },
  DRUSEN: { DRUSEN: 0.79, CNV: 0.12, NORMAL: 0.07, DME: 0.02 },
  NORMAL: { NORMAL: 0.94, DRUSEN: 0.04, DME: 0.01, CNV: 0.01 },
};

export default function StudioPage() {
  const [selectedSample, setSelectedSample] = useState("CNV");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("/images/oct-cnv.jpg");
  const [viewMode, setViewMode] = useState<"split" | "3d" | "2d">("split");
  const [elevation, setElevation] = useState(1.15);
  const [palette, setPalette] = useState<TopographyPalette>("optical");
  const [wireframe, setWireframe] = useState(false);
  const [scanEnabled, setScanEnabled] = useState(true);
  const [brightness, setBrightness] = useState(105);
  const [contrast, setContrast] = useState(110);
  const [invert, setInvert] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showAmsler, setShowAmsler] = useState(false);

  const [busy, setBusy] = useState(false);
  const [inspectData, setInspectData] = useState<InspectResponse | null>(null);
  const [analyzeResult, setAnalyzeResult] = useState<AnalyzeResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pdfBusy, setPdfBusy] = useState(false);

  useEffect(() => {
    return () => {
      if (previewUrl.startsWith("blob:")) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function selectSample(code: string) {
    const cond = getConditionByCode(code);
    if (!cond) return;
    setUploadedFile(null);
    setInspectData(null);
    setAnalyzeResult(null);
    setErrorMsg(null);
    setSelectedSample(code);
    setPreviewUrl(cond.sample_image);
  }

  async function handleFileChange(file: File | null) {
    if (!file) return;
    setErrorMsg(null);
    setInspectData(null);
    setAnalyzeResult(null);
    const localUrl = URL.createObjectURL(file);
    setUploadedFile(file);
    setPreviewUrl(localUrl);
    setBusy(true);
    try {
      const inspected = await inspectScan(file);
      setInspectData(inspected);
      const analyzed = await analyzeScan(file);
      setAnalyzeResult(analyzed);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed inspecting uploaded file.");
    } finally {
      setBusy(false);
    }
  }

  const isLivePrediction = analyzeResult?.ok === true;
  const activeCode = isLivePrediction ? analyzeResult.data.predicted_class : selectedSample;
  const activeCondition = getConditionByCode(activeCode) ?? PRIMARY_CONDITIONS[0];
  const probabilities = isLivePrediction
    ? analyzeResult.data.probabilities
    : !uploadedFile
      ? DEMO_PROBABILITIES[selectedSample] ?? DEMO_PROBABILITIES.NORMAL
      : null;
  const topConfidence = isLivePrediction
    ? analyzeResult.data.confidence
    : probabilities
      ? probabilities[activeCode] ?? 0
      : 0;

  async function handleExportJson() {
    if (!probabilities) return;
    const payload = {
      exported_at: new Date().toISOString(),
      mode: isLivePrediction ? "LIVE_MODEL_INFERENCE" : "DEMO_PREVIEW_ONLY",
      model_id: isLivePrediction ? analyzeResult.data.model_id : "illustrative-preview",
      predicted_class: activeCode,
      confidence: topConfidence,
      probabilities,
      image_quality: inspectData?.quality ?? null,
      disclaimer: GLOBAL_DISCLAIMER,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `retinascope-${activeCode.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleExportPdf() {
    if (!probabilities) return;
    setPdfBusy(true);
    setErrorMsg(null);
    try {
      const blob = await downloadPdfReport({
        case_label: uploadedFile ? uploadedFile.name : `Illustrative Reference (${selectedSample})`,
        predicted_class: activeCode,
        confidence: topConfidence,
        probabilities,
        model_id: isLivePrediction ? analyzeResult.data.model_id : "illustrative-demo-preview",
        is_demo_preview: !isLivePrediction,
        notes: isLivePrediction
          ? `Runtime: ${analyzeResult.data.runtime}, Latency: ${analyzeResult.data.inference_ms} ms`
          : "Illustrative preview plate only — not generated by trained clinical model weights.",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "retinascope-research-summary.pdf";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not export PDF report.");
    } finally {
      setPdfBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#020408] pt-28 pb-20">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        {/* Top Disclaimer Strip */}
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-rose-500/25 bg-rose-500/5 px-4 py-3 text-xs text-rose-200">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <p>{GLOBAL_DISCLAIMER}</p>
        </div>

        <div className="mb-8 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
              Diagnostic Studio
            </p>
            <h1 className="mt-2 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Live OCT Validation &amp; 3D Topography Workbench
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 lg:flex-nowrap">
            <span className="font-mono text-[10px] uppercase tracking-widest text-slate-500">
              Sample:
            </span>
            {PRIMARY_CONDITIONS.map((c) => (
              <button
                key={c.code}
                type="button"
                onClick={() => selectSample(c.code)}
                className={`rounded-md border px-3 py-1.5 font-mono text-xs uppercase tracking-wider transition-colors ${
                  !uploadedFile && selectedSample === c.code
                    ? "border-sky-400 bg-sky-400/15 text-sky-200"
                    : "border-slate-700 bg-slate-900/60 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                }`}
              >
                {c.code}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          {/* Left: 3D/2D Viewport + Controls */}
          <div className="space-y-4 lg:col-span-8">
            <div className="glass-panel overflow-hidden rounded-2xl">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setViewMode("split")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-mono text-xs ${
                      viewMode === "split"
                        ? "bg-sky-400/20 text-sky-200"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    <Columns2 className="h-3.5 w-3.5" /> Side-by-Side
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("3d")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-mono text-xs ${
                      viewMode === "3d"
                        ? "bg-sky-400/20 text-sky-200"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    <Box className="h-3.5 w-3.5" /> 3D Topography
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("2d")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-mono text-xs ${
                      viewMode === "2d"
                        ? "bg-sky-400/20 text-sky-200"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    <ImageIcon className="h-3.5 w-3.5" /> 2D B-Scan
                  </button>
                </div>
                <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  {uploadedFile
                    ? `Uploaded · ${uploadedFile.name}`
                    : `Illustrative Reference · ${selectedSample}`}
                </span>
              </div>

              <div className="relative h-[430px] bg-[#060a14] sm:h-[490px]">
                {viewMode === "split" ? (
                  <div className="grid h-full grid-cols-1 divide-y divide-slate-800 sm:grid-cols-2 sm:divide-x sm:divide-y-0">
                    <div className="relative flex h-full items-center justify-center overflow-hidden bg-black p-3">
                      <img
                        src={
                          showHeatmap && isLivePrediction && analyzeResult.data.gradcam_overlay_data_url
                            ? analyzeResult.data.gradcam_overlay_data_url
                            : previewUrl
                        }
                        alt="Retinal OCT 2D B-scan view"
                        className="max-h-full max-w-full rounded object-contain"
                        style={{
                          filter: `brightness(${brightness}%) contrast(${contrast}%) ${
                            invert ? "invert(1)" : ""
                          }`,
                        }}
                      />
                      {showAmsler && (
                        <div
                          className="pointer-events-none absolute inset-0 opacity-45"
                          style={{
                            backgroundImage:
                              "linear-gradient(to right, rgba(56,189,248,0.65) 1px, transparent 1px), linear-gradient(to bottom, rgba(56,189,248,0.65) 1px, transparent 1px)",
                            backgroundSize: "34px 34px",
                          }}
                        />
                      )}
                      <span className="pointer-events-none absolute top-2.5 left-2.5 rounded bg-[#04070d]/85 px-2 py-0.5 font-mono text-[10px] uppercase text-slate-300">
                        {showHeatmap && isLivePrediction && analyzeResult.data.gradcam_overlay_data_url
                          ? "2D + Grad-CAM++"
                          : "2D B-Scan"}
                      </span>
                    </div>
                    <div className="relative h-full">
                      <OctTopography3D
                        imageUrl={previewUrl}
                        elevation={elevation}
                        palette={palette}
                        wireframe={wireframe}
                        scanEnabled={scanEnabled}
                      />
                      <span className="pointer-events-none absolute top-2.5 left-2.5 rounded bg-[#04070d]/85 px-2 py-0.5 font-mono text-[10px] uppercase text-sky-300">
                        3D Luminance Mesh
                      </span>
                    </div>
                  </div>
                ) : viewMode === "3d" ? (
                  <OctTopography3D
                    imageUrl={previewUrl}
                    elevation={elevation}
                    palette={palette}
                    wireframe={wireframe}
                    scanEnabled={scanEnabled}
                  />
                ) : (
                  <div className="relative flex h-full w-full items-center justify-center bg-black p-4">
                    <img
                      src={
                        showHeatmap && isLivePrediction && analyzeResult.data.gradcam_overlay_data_url
                          ? analyzeResult.data.gradcam_overlay_data_url
                          : previewUrl
                      }
                      alt="Retinal OCT scan viewport"
                      className="max-h-full max-w-full rounded-lg object-contain"
                      style={{
                        filter: `brightness(${brightness}%) contrast(${contrast}%) ${
                          invert ? "invert(1)" : ""
                        }`,
                      }}
                    />
                    {showAmsler && (
                      <div
                        className="pointer-events-none absolute inset-0 opacity-45"
                        style={{
                          backgroundImage:
                            "linear-gradient(to right, rgba(56,189,248,0.65) 1px, transparent 1px), linear-gradient(to bottom, rgba(56,189,248,0.65) 1px, transparent 1px)",
                          backgroundSize: "38px 38px",
                        }}
                      />
                    )}
                  </div>
                )}
              </div>

              {/* Viewport Controls */}
              <div className="grid gap-4 border-t border-slate-800 bg-[#080d19] p-4 sm:grid-cols-3">
                {viewMode === "3d" || viewMode === "split" ? (
                  <>
                    <div>
                      <label className="flex justify-between font-mono text-[11px] uppercase tracking-wider text-slate-400">
                        <span>Elevation</span>
                        <span className="text-sky-300">{elevation.toFixed(2)}</span>
                      </label>
                      <input
                        type="range"
                        min={0.1}
                        max={2.4}
                        step={0.05}
                        value={elevation}
                        onChange={(e) => setElevation(Number(e.target.value))}
                        className="mt-2 h-1.5 w-full accent-sky-400"
                      />
                    </div>
                    <div>
                      <span className="block font-mono text-[11px] uppercase tracking-wider text-slate-400">
                        Shader Palette
                      </span>
                      <div className="mt-1.5 flex gap-1.5">
                        {(["optical", "grayscale", "thermal"] as TopographyPalette[]).map((p) => (
                          <button
                            key={p}
                            type="button"
                            onClick={() => setPalette(p)}
                            className={`flex-1 rounded border py-1 font-mono text-[10px] uppercase ${
                              palette === p
                                ? "border-sky-400 bg-sky-400/15 text-sky-200"
                                : "border-slate-700 text-slate-400"
                            }`}
                          >
                            {p}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-end gap-2">
                      <button
                        type="button"
                        onClick={() => setWireframe((w) => !w)}
                        className={`flex-1 rounded border px-2.5 py-1.5 font-mono text-[10px] uppercase ${
                          wireframe
                            ? "border-sky-400 bg-sky-400/15 text-sky-200"
                            : "border-slate-700 text-slate-400"
                        }`}
                      >
                        Wireframe
                      </button>
                      <button
                        type="button"
                        onClick={() => setScanEnabled((s) => !s)}
                        className={`flex-1 rounded border px-2.5 py-1.5 font-mono text-[10px] uppercase ${
                          scanEnabled
                            ? "border-teal-400 bg-teal-400/15 text-teal-200"
                            : "border-slate-700 text-slate-400"
                        }`}
                      >
                        Laser
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowAmsler((a) => !a)}
                        aria-label="Toggle measurement grid"
                        className={`inline-flex items-center justify-center rounded border px-2.5 py-1.5 font-mono text-[10px] uppercase ${
                          showAmsler
                            ? "border-sky-400 bg-sky-400/15 text-sky-200"
                            : "border-slate-700 text-slate-400"
                        }`}
                      >
                        <Grid3x3 className="h-3.5 w-3.5" />
                      </button>
                      {isLivePrediction && analyzeResult.data.gradcam_overlay_data_url && (
                        <button
                          type="button"
                          onClick={() => setShowHeatmap((h) => !h)}
                          aria-label="Toggle Grad-CAM++ heatmap"
                          className={`inline-flex items-center justify-center rounded border px-2.5 py-1.5 font-mono text-[10px] uppercase ${
                            showHeatmap
                              ? "border-amber-400 bg-amber-400/15 text-amber-200"
                              : "border-slate-700 text-slate-400"
                          }`}
                        >
                          <Layers className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </>
                ) : (
                  <>
                    <div>
                      <label className="flex justify-between font-mono text-[11px] uppercase tracking-wider text-slate-400">
                        <span>Brightness</span>
                        <span className="text-sky-300">{brightness}%</span>
                      </label>
                      <input
                        type="range"
                        min={50}
                        max={180}
                        value={brightness}
                        onChange={(e) => setBrightness(Number(e.target.value))}
                        className="mt-2 h-1.5 w-full accent-sky-400"
                      />
                    </div>
                    <div>
                      <label className="flex justify-between font-mono text-[11px] uppercase tracking-wider text-slate-400">
                        <span>Contrast</span>
                        <span className="text-sky-300">{contrast}%</span>
                      </label>
                      <input
                        type="range"
                        min={60}
                        max={200}
                        value={contrast}
                        onChange={(e) => setContrast(Number(e.target.value))}
                        className="mt-2 h-1.5 w-full accent-sky-400"
                      />
                    </div>
                    <div className="flex items-end">
                      <button
                        type="button"
                        onClick={() => setInvert((v) => !v)}
                        className={`w-full rounded border px-3 py-1.5 font-mono text-[11px] uppercase ${
                          invert
                            ? "border-sky-400 bg-sky-400/15 text-sky-200"
                            : "border-slate-700 text-slate-400"
                        }`}
                      >
                        <Sliders className="mr-1.5 inline h-3 w-3" />
                        Invert Grayscale
                      </button>
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Secure Upload Dropzone */}
            <label className="glass-panel flex cursor-pointer items-center justify-between gap-4 rounded-2xl border-dashed border-sky-400/35 p-5 transition-colors hover:border-sky-400/70">
              <div className="flex items-center gap-4">
                <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-400/15 text-sky-300">
                  <Upload className="h-5 w-5" />
                </span>
                <div>
                  <p className="font-medium text-white">
                    Upload an OCT B-scan (JPEG, PNG, TIFF, BMP · max 15 MB)
                  </p>
                  <p className="text-xs text-slate-400">
                    Decoded strictly in memory with magic-byte validation, EXIF stripping, and
                    decompression-bomb guards. Zero server disk writes.
                  </p>
                </div>
              </div>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp"
                className="sr-only"
                onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
              />
              <span className="shrink-0 rounded-md bg-slate-800 px-3.5 py-2 text-xs font-medium text-white">
                {busy ? "Inspecting..." : "Choose File"}
              </span>
            </label>
          </div>

          {/* Right: Validation, Prediction & Report Panel */}
          <div className="space-y-4 lg:col-span-4">
            {errorMsg && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-200">
                {errorMsg}
              </div>
            )}

            {/* Status / Honest Inference Mode */}
            <div className="glass-panel rounded-2xl p-5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                  Analysis Engine
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                    isLivePrediction
                      ? "bg-teal-400/15 text-teal-300"
                      : "bg-amber-400/15 text-amber-300"
                  }`}
                >
                  {isLivePrediction ? "Live Inference" : "Preview / Unloaded"}
                </span>
              </div>

              {analyzeResult && !analyzeResult.ok && (
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-400/30 bg-amber-400/10 p-3 text-xs leading-relaxed text-amber-100">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <p>{analyzeResult.message}</p>
                </div>
              )}

              {inspectData && (
                <div className="mt-4 space-y-2 rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Validation</span>
                    <span className="flex items-center gap-1 font-mono text-teal-300">
                      <CheckCircle2 className="h-3.5 w-3.5" /> {inspectData.format} ·{" "}
                      {inspectData.width}×{inspectData.height}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Aspect Ratio</span>
                    <span className="font-mono text-slate-200">
                      {(inspectData.width / Math.max(1, inspectData.height)).toFixed(2)} : 1
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Grayscale OCT Check</span>
                    <span className="font-mono text-slate-200">
                      {inspectData.quality.likely_grayscale_oct ? "PASS" : "WARN"}
                    </span>
                  </div>
                  {inspectData.width / Math.max(1, inspectData.height) > 2.2 && (
                    <p className="text-[11px] text-amber-300">
                      • Wide B-scan aspect ratio ({(inspectData.width / inspectData.height).toFixed(2)}:1). Retinal-band ROI cropping is recommended so subtle drusen mounds are not compressed.
                    </p>
                  )}
                  {inspectData.quality.warnings.map((w) => (
                    <p key={w} className="text-[11px] text-amber-300">
                      • {w}
                    </p>
                  ))}
                </div>
              )}

              {probabilities && (
                <div className="mt-5 space-y-4">
                  <div>
                    <p className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                      {isLivePrediction ? "Predicted Class" : "Illustrative Demo Output"}
                    </p>
                    <p className="mt-1 font-[family-name:var(--font-display)] text-2xl font-semibold text-white">
                      {activeCondition.name}
                    </p>
                    <p className="font-mono text-xs tabular-nums text-sky-300">
                      {(topConfidence * 100).toFixed(1)}%{" "}
                      {isLivePrediction ? "calibrated confidence" : "(synthetic preview value)"}
                    </p>
                    {isLivePrediction &&
                      (analyzeResult.data.predicted_class === "NORMAL" ||
                        analyzeResult.data.predicted_class === "DRUSEN") &&
                      (topConfidence < 0.85 ||
                        (analyzeResult.data.probabilities.DRUSEN ?? 0) >= 0.08) && (
                        <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-amber-400/35 bg-amber-400/10 p-2.5 text-[11px] leading-relaxed text-amber-100">
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                          <span>
                            Subtle RPE/drusen probability signal detected ({((analyzeResult.data.probabilities.DRUSEN ?? 0) * 100).toFixed(1)}% DRUSEN). Early micro-drusen can resemble normal B-scans — verify manually on high-contrast 2D zoom.
                          </span>
                        </div>
                      )}
                  </div>

                  <div className="space-y-2.5">
                    {Object.entries(probabilities)
                      .sort(([, a], [, b]) => b - a)
                      .map(([cls, prob]) => (
                        <div key={cls}>
                          <div className="flex justify-between font-mono text-xs">
                            <span className="text-slate-300">{cls}</span>
                            <span className="tabular-nums text-slate-400">
                              {(prob * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className="h-full rounded-full transition-all"
                              style={{
                                width: `${Math.max(2, prob * 100)}%`,
                                backgroundColor:
                                  getConditionByCode(cls)?.accent_hex ?? "#38bdf8",
                              }}
                            />
                          </div>
                        </div>
                      ))}
                  </div>

                  <div className="flex gap-2 pt-2">
                    <button
                      type="button"
                      onClick={handleExportPdf}
                      disabled={pdfBusy}
                      className="inline-flex h-10 flex-1 items-center justify-center gap-1.5 rounded-md bg-sky-400 px-3 text-xs font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-60"
                    >
                      <FileText className="h-3.5 w-3.5" />
                      {pdfBusy ? "Building..." : "Export PDF"}
                    </button>
                    <button
                      type="button"
                      onClick={handleExportJson}
                      className="inline-flex h-10 items-center justify-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 text-xs font-medium text-white hover:border-slate-500"
                    >
                      <Download className="h-3.5 w-3.5" /> JSON
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Clinical Context Panel */}
            <div className="glass-panel rounded-2xl p-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                  Cited Reference Guidance
                </span>
                <span
                  className="font-mono text-[11px]"
                  style={{ color: activeCondition.accent_hex }}
                >
                  {activeCondition.urgency_label}
                </span>
              </div>
              <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
                {activeCondition.guidance.clinical_pathway.map((line) => (
                  <li key={line} className="flex gap-2">
                    <span className="text-sky-400">•</span>
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-4 border-t border-slate-800 pt-3 font-mono text-[10px] text-slate-500">
                Sources: {activeCondition.references.map((r) => r.source).join(" · ")}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
