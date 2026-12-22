"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight, Compass, Eye, Pause, Play, Sparkles } from "lucide-react";
import { HeroEyeScene, type EyeCameraPreset } from "@/components/three/HeroEyeScene";

const PRESETS: { id: EyeCameraPreset; label: string; caption: string }[] = [
  { id: "overview", label: "3/4 Cutaway", caption: "Anterior cornea + posterior retinal fundus" },
  { id: "cornea", label: "Cornea & Iris", caption: "IOR 1.376 tear dome & parallax iris crypts" },
  { id: "macula", label: "Posterior Macula", caption: "Real fundus disc + 840 nm OCT laser sweep" },
];

export function HeroShowcase() {
  const [preset, setPreset] = useState<EyeCameraPreset>("overview");
  const [dilation, setDilation] = useState(0.96);
  const [paused, setPaused] = useState(false);

  const activeMeta = PRESETS.find((p) => p.id === preset) ?? PRESETS[0];

  return (
    <section className="relative flex min-h-screen flex-col justify-between overflow-hidden bg-[#04070d] pt-16">
      {/* Subtle atmospheric backdrop grounded in real macro lighting */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_70%_48%,rgba(56,189,248,0.14),transparent_42%),radial-gradient(circle_at_24%_82%,rgba(245,158,11,0.06),transparent_40%)]" />
        <div className="optical-grid absolute inset-0 opacity-60" />
      </div>

      {/* Full-viewport interactive 3D eye canvas anchored right */}
      <div className="relative z-10 mx-auto grid w-full max-w-7xl flex-1 items-center gap-6 px-5 py-10 sm:px-8 lg:grid-cols-12 lg:py-0">
        <div className="space-y-6 lg:col-span-5">
          <div
            data-hero-stagger
            className="inline-flex items-center gap-2 rounded-full border border-sky-400/25 bg-sky-400/10 px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.14em] whitespace-nowrap text-sky-300 sm:px-3.5 sm:text-[11px] sm:tracking-[0.18em]"
          >
            <Sparkles className="h-3.5 w-3.5 shrink-0" />
            Retinal OCT Platform · v2.0
          </div>

          <h1
            data-hero-stagger
            className="font-[family-name:var(--font-display)] text-4xl font-semibold leading-[1.03] tracking-tight text-white sm:text-6xl lg:text-[62px]"
          >
            Living optics.
            <span className="block text-slate-400">Clinical precision.</span>
          </h1>

          <p data-hero-stagger className="max-w-md text-base leading-relaxed text-slate-300">
            Explore an anatomically layered 3D human eye mapped with real macro iris and fundus
            photography, simulate how retinal disease alters daily sight, and inspect OCT B-scans
            with calibrated PyTorch models.
          </p>

          <div data-hero-stagger className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              href="/studio"
              className="inline-flex h-12 items-center gap-2 rounded-md bg-sky-400 px-6 text-sm font-semibold text-slate-950 transition-all hover:bg-sky-300 active:scale-[0.98]"
            >
              Analyze an OCT Scan
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/atlas"
              className="inline-flex h-12 items-center gap-2 rounded-md border border-slate-700 bg-slate-900/60 px-5 text-sm font-medium text-white backdrop-blur transition-colors hover:border-slate-500 hover:bg-slate-800/80"
            >
              3D Disease Atlas
            </Link>
          </div>

          {/* Interactive 3D Camera & Pupil Optics Console */}
          <div
            data-hero-stagger
            className="glass-panel max-w-md space-y-4 rounded-2xl p-4"
          >
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-widest text-slate-400">
                <Compass className="h-3.5 w-3.5 text-sky-400" />
                Live Optics Control
              </span>
              <button
                type="button"
                onClick={() => setPaused((p) => !p)}
                aria-label={paused ? "Resume 3D eye motion" : "Pause 3D eye motion"}
                className="inline-flex h-7 items-center gap-1 rounded border border-slate-700 px-2 font-mono text-[10px] uppercase text-slate-300 hover:border-sky-400 hover:text-white"
              >
                {paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
                {paused ? "Play" : "Pause"}
              </button>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setPreset(p.id)}
                  className={`rounded-md border px-2 py-2 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                    preset === p.id
                      ? "border-sky-400 bg-sky-400/20 text-white"
                      : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-3">
              <Eye className="h-3.5 w-3.5 shrink-0 text-amber-300" />
              <span className="w-14 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Pupil
              </span>
              <input
                type="range"
                min={0.62}
                max={1.32}
                step={0.01}
                value={dilation}
                onChange={(e) => setDilation(Number(e.target.value))}
                aria-label="Adjust live pupil dilation"
                className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-slate-700 accent-sky-400"
              />
              <span className="w-12 text-right font-mono text-[11px] tabular-nums text-sky-300">
                {(dilation * 3.8).toFixed(1)}mm
              </span>
            </div>

            <p className="font-mono text-[10px] text-slate-400">{activeMeta.caption}</p>
          </div>
        </div>

        {/* Interactive Photorealistic 3D Human Eye Stage */}
        <div className="relative h-[430px] sm:h-[560px] lg:col-span-7 lg:h-[690px]">
          <HeroEyeScene preset={preset} pupilDilation={dilation} paused={paused} />
          <div className="pointer-events-none absolute right-4 bottom-4 rounded-md bg-[#04070d]/75 px-3 py-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400 backdrop-blur">
            Drag to orbit · Real iris &amp; fundus textures
          </div>
        </div>
      </div>

      {/* Bottom editorial ticker bar */}
      <div className="relative z-10 border-t border-slate-800/70 bg-[#04070d]/70 backdrop-blur">
        <div className="mx-auto grid max-w-7xl grid-cols-2 divide-x divide-slate-800/70 px-5 font-mono text-xs sm:grid-cols-4 sm:px-8">
          {[
            { k: "Wavelength", v: "840 nm SD-OCT" },
            { k: "Cornea IOR", v: "1.376 Physical" },
            { k: "Histological Stack", v: "10 Retinal Layers" },
            { k: "Pathology Atlas", v: "8 Clinical Classes" },
          ].map((item) => (
            <div key={item.k} className="px-4 py-3.5 first:pl-0">
              <span className="block text-[10px] uppercase tracking-widest text-slate-500">
                {item.k}
              </span>
              <span className="mt-0.5 block font-medium text-slate-200">{item.v}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
