"use client";

import { useState } from "react";
import { Eye, Grid3x3 } from "lucide-react";

type VisionMode = "NORMAL" | "DRUSEN" | "DME" | "CNV";

const MODES: {
  id: VisionMode;
  label: string;
  accent: string;
  symptom: string;
  dailyImpact: string;
}[] = [
  {
    id: "NORMAL",
    label: "Normal Sight",
    accent: "#14b8a6",
    symptom: "Sharp central acuity & straight lines",
    dailyImpact: "Faces, architectural edges, and reading menus remain crisp across the fovea.",
  },
  {
    id: "DRUSEN",
    label: "Drusen (Early AMD)",
    accent: "#f59e0b",
    symptom: "Subtle central haze & dim-light decline",
    dailyImpact:
      "Often asymptomatic early on; fine contrast fades in low light and small straight lines soften near the center.",
  },
  {
    id: "DME",
    label: "DME (Fluid Swelling)",
    accent: "#38bdf8",
    symptom: "Washed-out color & patchy macular blur",
    dailyImpact:
      "Intraretinal fluid scatters light inside the macula, producing hazy patches and muted contrast.",
  },
  {
    id: "CNV",
    label: "CNV (Wet AMD)",
    accent: "#fb7185",
    symptom: "Wavy metamorphopsia & central scotoma",
    dailyImpact:
      "Subretinal fluid lifts the fovea, bending doorframes and signs into waves with a dark blind spot centrally.",
  },
];

export function PatientVisionSimulator() {
  const [mode, setMode] = useState<VisionMode>("CNV");
  const [split, setSplit] = useState(55);
  const [showGrid, setShowGrid] = useState(false);

  const meta = MODES.find((m) => m.id === mode) ?? MODES[0];

  const filterId = mode === "CNV" ? "url(#cnv-warp)" : mode === "DME" ? "url(#dme-blur)" : undefined;

  return (
    <section className="relative border-t border-slate-800/80 bg-[#060a14] py-20 lg:py-28">
      {/* Real SVG optical filters for authentic metamorphopsia distortion & retinal blur */}
      <svg className="pointer-events-none absolute h-0 w-0" aria-hidden="true">
        <defs>
          <filter id="cnv-warp" x="-5%" y="-5%" width="110%" height="110%">
            <feTurbulence type="fractalNoise" baseFrequency="0.018 0.022" numOctaves="2" seed="7" result="noise" />
            <feDisplacementMap in="SourceGraphic" in2="noise" scale="14" xChannelSelector="R" yChannelSelector="G" />
            <feGaussianBlur stdDeviation="0.5" />
          </filter>
          <filter id="dme-blur">
            <feGaussianBlur stdDeviation="3.4" />
            <feColorMatrix
              type="matrix"
              values="0.9 0.05 0.05 0 0  0.05 0.88 0.05 0 0  0.05 0.05 0.82 0 0  0 0 0 1 0"
            />
          </filter>
        </defs>
      </svg>

      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div data-cine-reveal className="mb-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <p className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-amber-300">
              <Eye className="h-3.5 w-3.5" />
              Patient Perspective Simulator
            </p>
            <h2 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
              See what macular disease does to everyday sight.
            </h2>
            <p className="mt-3 text-base leading-relaxed text-slate-400">
              Drag the divider across a real daylight street view to compare healthy foveal acuity
              against clinically modeled distortion, blur, and central blind-spot progression.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowGrid((g) => !g)}
            className={`inline-flex h-10 items-center gap-2 rounded-md border px-4 font-mono text-xs uppercase tracking-wider transition-colors ${
              showGrid
                ? "border-sky-400 bg-sky-400/15 text-sky-200"
                : "border-slate-700 bg-slate-900/60 text-slate-300 hover:border-slate-500"
            }`}
          >
            <Grid3x3 className="h-3.5 w-3.5" />
            {showGrid ? "Hide Amsler Grid" : "Overlay Amsler Grid"}
          </button>
        </div>

        {/* Mode selector pills */}
        <div className="mb-5 flex flex-wrap gap-2" role="tablist" aria-label="Select vision simulation mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={mode === m.id}
              onClick={() => setMode(m.id)}
              className={`rounded-md border px-4 py-2 font-mono text-xs uppercase tracking-wider transition-all ${
                mode === m.id
                  ? "border-white/40 bg-slate-800 text-white"
                  : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-600 hover:text-slate-200"
              }`}
              style={
                mode === m.id ? { boxShadow: `inset 0 -2px 0 ${m.accent}` } : undefined
              }
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Split-screen realistic POV comparison */}
        <div className="relative aspect-[16/9] w-full overflow-hidden rounded-2xl border border-slate-700/80 bg-black shadow-2xl">
          {/* Right / Base: Crisp Healthy Normal Sight */}
          <img
            src="/images/patient-pov-scene.jpg"
            alt="Crisp daylight European street scene representing healthy macular vision"
            className="h-full w-full object-cover"
          />

          {/* Left / Clipped: Simulated Pathology Vision */}
          <div
            className="pointer-events-none absolute inset-0"
            style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
          >
            <img
              src="/images/patient-pov-scene.jpg"
              alt=""
              className="h-full w-full object-cover"
              style={{
                filter:
                  mode === "CNV"
                    ? `${filterId} contrast(0.92)`
                    : mode === "DME"
                      ? `${filterId} brightness(0.94)`
                      : mode === "DRUSEN"
                        ? "contrast(0.86) brightness(0.92) blur(1.1px)"
                        : "none",
              }}
            />

            {/* Central macular scotoma / fluid haze overlays */}
            {mode === "DRUSEN" && (
              <div
                className="absolute inset-0"
                style={{
                  background:
                    "radial-gradient(ellipse 26% 28% at 50% 50%, rgba(16, 14, 12, 0.36), rgba(30, 26, 22, 0.12) 60%, transparent 80%)",
                }}
              />
            )}
            {mode === "DME" && (
              <div
                className="absolute inset-0"
                style={{
                  background:
                    "radial-gradient(ellipse 32% 30% at 46% 48%, rgba(226, 232, 240, 0.25), transparent 62%), radial-gradient(ellipse 18% 20% at 62% 54%, rgba(15, 23, 42, 0.32), transparent 68%)",
                }}
              />
            )}
            {mode === "CNV" && (
              <div
                className="absolute inset-0"
                style={{
                  background:
                    "radial-gradient(ellipse 19% 25% at 50% 50%, rgba(3, 4, 8, 0.94) 15%, rgba(12, 10, 12, 0.72) 50%, rgba(12, 12, 16, 0.18) 76%, transparent 92%)",
                }}
              />
            )}

            {/* Optional distorted Amsler grid inside simulated side */}
            {showGrid && (
              <div
                className="absolute inset-0 opacity-65"
                style={{
                  filter: mode === "CNV" ? "url(#cnv-warp)" : mode === "DME" ? "blur(1px)" : "none",
                  backgroundImage:
                    "linear-gradient(to right, rgba(255,255,255,0.65) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.65) 1px, transparent 1px)",
                  backgroundSize: "42px 42px",
                }}
              />
            )}
          </div>

          {/* Healthy side Amsler grid */}
          {showGrid && (
            <div
              className="pointer-events-none absolute inset-0 opacity-45"
              style={{
                clipPath: `inset(0 0 0 ${split}%)`,
                backgroundImage:
                  "linear-gradient(to right, rgba(20,184,166,0.75) 1px, transparent 1px), linear-gradient(to bottom, rgba(20,184,166,0.75) 1px, transparent 1px)",
                backgroundSize: "42px 42px",
              }}
            />
          )}

          {/* Divider */}
          <div
            className="pointer-events-none absolute inset-y-0 w-px bg-white/90 shadow-[0_0_20px_rgba(255,255,255,0.8)]"
            style={{ left: `${split}%` }}
          >
            <div className="absolute top-1/2 left-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/80 bg-[#04070d]/85 font-mono text-xs text-white backdrop-blur">
              ↔
            </div>
          </div>

          {/* Corner tags */}
          <div className="pointer-events-none absolute top-4 left-4 rounded-md bg-[#04070d]/80 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-white backdrop-blur">
            <span style={{ color: meta.accent }}>●</span> Simulated · {meta.label}
          </div>
          <div className="pointer-events-none absolute top-4 right-4 rounded-md bg-[#04070d]/80 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-teal-300 backdrop-blur">
            Reference · Normal 20/20
          </div>

          <input
            type="range"
            min={6}
            max={94}
            value={split}
            onChange={(e) => setSplit(Number(e.target.value))}
            aria-label="Drag to compare simulated retinal disease vision with normal sight"
            className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
          />
        </div>

        <div className="mt-5 grid gap-4 rounded-xl border border-slate-800 bg-[#0b1120]/60 p-5 sm:grid-cols-2">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
              Primary Visual Symptom
            </p>
            <p className="mt-1 font-medium text-white" style={{ color: meta.accent }}>
              {meta.symptom}
            </p>
          </div>
          <div>
            <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
              Daily Life Impact
            </p>
            <p className="mt-1 text-sm text-slate-300">{meta.dailyImpact}</p>
          </div>
        </div>
      </div>
    </section>
  );
}
