"use client";

import { useState } from "react";

const HOTSPOTS = [
  {
    id: "01",
    name: "Tear Film & Corneal Dome",
    x: 24,
    y: 44,
    metric: "IOR 1.376 · ~550 µm",
    detail:
      "Provides ~70% of the eye's refractive power. Slit-lamp optical coherence reflections confirm surface smoothness and tear-film integrity.",
  },
  {
    id: "02",
    name: "Anterior Chamber",
    x: 34,
    y: 54,
    metric: "Depth ~3.0 mm",
    detail:
      "Optically clear aqueous humor separates cornea from iris, creating real visual depth and refractive parallax beneath the wet corneal shell.",
  },
  {
    id: "03",
    name: "Iris Stroma & Pupil",
    x: 49,
    y: 47,
    metric: "Aperture 2.0–8.0 mm",
    detail:
      "Radial collagen fibers and pigmented crypts modulate incoming 840 nm imaging light before it converges onto the macula.",
  },
  {
    id: "04",
    name: "Posterior Optical Axis",
    x: 68,
    y: 50,
    metric: "Axial Length ~24 mm",
    detail:
      "Low-coherence near-infrared beams travel through the vitreous cavity to resolve micrometer-scale cross-sections of all 10 retinal layers.",
  },
];

export function OpticalJourneySection() {
  const [active, setActive] = useState(HOTSPOTS[0]);

  return (
    <section className="relative border-t border-slate-800/80 bg-[#04070d] py-20 lg:py-28">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="grid items-center gap-10 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <div data-cine-clip className="relative overflow-hidden rounded-2xl border border-slate-800">
              <img
                src="/images/eye-slit-lamp-macro.jpg"
                alt="Ultra-macro studio side profile of a human eye illuminated by a razor-thin horizontal optical light slit"
                className="aspect-[16/9] w-full object-cover"
              />
              {HOTSPOTS.map((spot) => {
                const isSelected = active.id === spot.id;
                return (
                  <button
                    key={spot.id}
                    type="button"
                    onClick={() => setActive(spot)}
                    onMouseEnter={() => setActive(spot)}
                    style={{ left: `${spot.x}%`, top: `${spot.y}%` }}
                    aria-label={`Inspect ${spot.name}`}
                    className={`absolute flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border font-mono text-[10px] font-semibold transition-all ${
                      isSelected
                        ? "scale-110 border-sky-300 bg-sky-400 text-slate-950 shadow-[0_0_24px_rgba(56,189,248,0.85)]"
                        : "border-white/70 bg-[#04070d]/70 text-white backdrop-blur hover:border-sky-300"
                    }`}
                  >
                    {spot.id}
                  </button>
                );
              })}
            </div>
          </div>

          <div data-cine-reveal className="space-y-6 lg:col-span-5">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
              Slit-Lamp Optics &amp; Light Path
            </p>
            <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              From corneal surface to sub-micron retina.
            </h2>

            <div className="glass-panel rounded-2xl p-5">
              <div className="flex items-center justify-between font-mono text-[11px]">
                <span className="text-sky-300">POINT {active.id}</span>
                <span className="text-slate-400">{active.metric}</span>
              </div>
              <h3 className="mt-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
                {active.name}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-300">{active.detail}</p>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {HOTSPOTS.map((spot) => (
                <button
                  key={spot.id}
                  type="button"
                  onClick={() => setActive(spot)}
                  className={`rounded-lg border px-3 py-2.5 text-left transition-colors ${
                    active.id === spot.id
                      ? "border-sky-400/70 bg-sky-400/10 text-white"
                      : "border-slate-800 bg-slate-900/40 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <span className="block font-mono text-[10px] text-sky-400">{spot.id}</span>
                  <span className="text-xs font-medium">{spot.name}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
