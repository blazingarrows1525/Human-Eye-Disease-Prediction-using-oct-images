"use client";

import { useState } from "react";
import { Eye, Grid3x3, MousePointerClick, SplitSquareHorizontal } from "lucide-react";

type VisionMode = "NORMAL" | "DRUSEN" | "DME" | "CNV";
type InteractMode = "split" | "gaze";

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
  const [interactMode, setInteractMode] = useState<InteractMode>("gaze");
  const [split, setSplit] = useState(55);
  const [gaze, setGaze] = useState({ x: 52, y: 46 });
  const [showGrid, setShowGrid] = useState(false);

  const meta = MODES.find((m) => m.id === mode) ?? MODES[0];
  const filterId = mode === "CNV" ? "url(#cnv-warp)" : mode === "DME" ? "url(#dme-blur)" : undefined;

  function onGazeMove(e: React.PointerEvent<HTMLDivElement>) {
    if (interactMode !== "gaze") return;
    const rect = e.currentTarget.getBoundingClientRect();
    setGaze({
      x: Math.max(8, Math.min(92, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100)),
      y: Math.max(8, Math.min(92, ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100)),
    });
  }

  return (
    <section className="relative border-t border-white/10 bg-[#020408] py-24 lg:py-36">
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

      <div className="mx-auto max-w-7xl px-6 sm:px-10">
        <div data-cine-reveal className="mb-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <p className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.22em] text-amber-300">
              <Eye className="h-3.5 w-3.5" />
              Patient Perspective Simulator
            </p>
            <h2 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-medium tracking-[-0.025em] text-white sm:text-5xl">
              See what macular disease does to everyday sight.
            </h2>
            <p className="mt-3 text-base leading-relaxed text-slate-400">
              Switch between a cursor-following foveal blind spot and a side-by-side optical
              divider across a real daylight street view.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setInteractMode("gaze")}
              className={`inline-flex h-10 items-center gap-1.5 rounded-full border px-4 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                interactMode === "gaze"
                  ? "border-white/35 bg-white/12 text-white"
                  : "border-white/10 bg-white/[0.02] text-slate-400 hover:text-white"
              }`}
            >
              <MousePointerClick className="h-3.5 w-3.5" />
              Gaze Scotoma
            </button>
            <button
              type="button"
              onClick={() => setInteractMode("split")}
              className={`inline-flex h-10 items-center gap-1.5 rounded-full border px-4 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                interactMode === "split"
                  ? "border-white/35 bg-white/12 text-white"
                  : "border-white/10 bg-white/[0.02] text-slate-400 hover:text-white"
              }`}
            >
              <SplitSquareHorizontal className="h-3.5 w-3.5" />
              Split Slider
            </button>
            <button
              type="button"
              onClick={() => setShowGrid((g) => !g)}
              className={`inline-flex h-10 items-center gap-1.5 rounded-full border px-4 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                showGrid
                  ? "border-sky-400/70 bg-sky-400/15 text-sky-200"
                  : "border-white/10 bg-white/[0.02] text-slate-400 hover:text-white"
              }`}
            >
              <Grid3x3 className="h-3.5 w-3.5" />
              Amsler Grid
            </button>
          </div>
        </div>

        {/* Mode Selector Pills */}
        <div className="mb-5 flex flex-wrap gap-2" role="tablist" aria-label="Select vision simulation mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={mode === m.id}
              onClick={() => setMode(m.id)}
              className={`rounded-full border px-4 py-2 font-mono text-[11px] uppercase tracking-wider transition-all ${
                mode === m.id
                  ? "border-white/40 bg-white/12 text-white"
                  : "border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/25 hover:text-white"
              }`}
              style={mode === m.id ? { boxShadow: `inset 0 -2px 0 ${m.accent}` } : undefined}
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Machined Double-Bezel Viewport */}
        <div className="bezel-outer">
          <div
            onPointerMove={onGazeMove}
            onPointerDown={onGazeMove}
            className="bezel-inner relative aspect-[16/9] w-full overflow-hidden bg-black touch-none"
          >
            {/* Base: Healthy 20/20 Sight */}
            <img
              src="/images/patient-pov-scene.jpg"
              alt="Crisp daylight European street scene representing healthy macular vision"
              className="h-full w-full object-cover"
            />

            {/* Distorted Overlay Layer */}
            <div
              className="pointer-events-none absolute inset-0"
              style={
                interactMode === "split"
                  ? { clipPath: `inset(0 ${100 - split}% 0 0)` }
                  : mode === "NORMAL"
                    ? { opacity: 0 }
                    : {
                        WebkitMaskImage: `radial-gradient(circle 190px at ${gaze.x}% ${gaze.y}%, black 42%, transparent 98%)`,
                        maskImage: `radial-gradient(circle 190px at ${gaze.x}% ${gaze.y}%, black 42%, transparent 98%)`,
                      }
              }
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
                          ? "contrast(0.84) brightness(0.9) blur(1.2px)"
                          : "none",
                }}
              />

              {/* Dark Central Scotoma following Gaze or Split Center */}
              {mode === "DRUSEN" && (
                <div
                  className="absolute inset-0"
                  style={{
                    background: `radial-gradient(ellipse 22% 25% at ${interactMode === "gaze" ? `${gaze.x}% ${gaze.y}%` : "50% 50%"}, rgba(16, 14, 12, 0.42), transparent 72%)`,
                  }}
                />
              )}
              {mode === "DME" && (
                <div
                  className="absolute inset-0"
                  style={{
                    background: `radial-gradient(ellipse 24% 26% at ${interactMode === "gaze" ? `${gaze.x}% ${gaze.y}%` : "48% 50%"}, rgba(226, 232, 240, 0.28), transparent 68%)`,
                  }}
                />
              )}
              {mode === "CNV" && (
                <div
                  className="absolute inset-0"
                  style={{
                    background: `radial-gradient(ellipse 14% 20% at ${interactMode === "gaze" ? `${gaze.x}% ${gaze.y}%` : "50% 50%"}, rgba(3, 4, 8, 0.96) 15%, rgba(12, 10, 12, 0.72) 55%, transparent 94%)`,
                  }}
                />
              )}

              {showGrid && (
                <div
                  className="absolute inset-0 opacity-70"
                  style={{
                    filter: mode === "CNV" ? "url(#cnv-warp)" : mode === "DME" ? "blur(1px)" : "none",
                    backgroundImage:
                      "linear-gradient(to right, rgba(255,255,255,0.65) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.65) 1px, transparent 1px)",
                    backgroundSize: "42px 42px",
                  }}
                />
              )}
            </div>

            {showGrid && interactMode === "split" && (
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

            {/* Split Slider Handle */}
            {interactMode === "split" && (
              <>
                <div
                  className="pointer-events-none absolute inset-y-0 w-px bg-white/90 shadow-[0_0_20px_rgba(255,255,255,0.8)]"
                  style={{ left: `${split}%` }}
                >
                  <div className="absolute top-1/2 left-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/80 bg-[#020408]/85 font-mono text-xs text-white backdrop-blur">
                    ↔
                  </div>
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
              </>
            )}

            {/* Subtle Gaze Reticle Ring */}
            {interactMode === "gaze" && mode !== "NORMAL" && (
              <div
                className="pointer-events-none absolute h-20 w-20 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/25"
                style={{ left: `${gaze.x}%`, top: `${gaze.y}%` }}
              />
            )}

            <div className="pointer-events-none absolute top-4 left-4 rounded-full border border-white/15 bg-[#020408]/78 px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-white backdrop-blur">
              <span style={{ color: meta.accent }}>●</span> {meta.label}
              {interactMode === "gaze" ? " · Move Cursor to Look" : ""}
            </div>
            <div className="pointer-events-none absolute top-4 right-4 hidden rounded-full border border-white/15 bg-[#020408]/78 px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-teal-300 backdrop-blur sm:block">
              Reference · 20/20 Fovea
            </div>
          </div>
        </div>

        <div className="mt-6 grid gap-6 border-t border-white/10 pt-6 sm:grid-cols-2">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
              Primary Visual Symptom
            </p>
            <p className="mt-1 text-base font-medium" style={{ color: meta.accent }}>
              {meta.symptom}
            </p>
          </div>
          <div>
            <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
              Daily Life Impact
            </p>
            <p className="mt-1 text-sm leading-relaxed text-slate-300">{meta.dailyImpact}</p>
          </div>
        </div>
      </div>
    </section>
  );
}
