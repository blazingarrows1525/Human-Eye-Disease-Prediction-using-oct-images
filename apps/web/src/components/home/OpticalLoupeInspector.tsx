"use client";

import { useState } from "react";
import { Search } from "lucide-react";
import { PRIMARY_CONDITIONS } from "@/lib/content";

const MODES = [
  ...PRIMARY_CONDITIONS.map((c) => ({
    code: c.code,
    label: c.code,
    title: c.name,
    subtitle: `${c.affected_layers.length ? c.affected_layers.join(" · ") : "All layers intact"}`,
    image: c.sample_image,
    accent: c.accent_hex,
    note: c.oct_hallmarks[0] ?? c.summary,
  })),
  {
    code: "FUNDUS",
    label: "Fundus Macro",
    title: "En-Face Posterior Pole",
    subtitle: "Optic Disc · Macula · Vessel Arcades",
    image: "/images/retinal-fundus-macro.jpg",
    accent: "#f59e0b",
    note: "Widefield view illustrating retinal vascular branching converging into the optic nerve head.",
  },
];

export function OpticalLoupeInspector() {
  const [activeCode, setActiveCode] = useState("DRUSEN");
  const [lens, setLens] = useState({ x: 52, y: 54, active: false });

  const item = MODES.find((m) => m.code === activeCode) ?? MODES[0];
  const ZOOM = 2.6;

  function updateFromEvent(e: React.PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(4, Math.min(96, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
    const y = Math.max(4, Math.min(96, ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100));
    setLens({ x, y, active: true });
  }

  return (
    <section className="relative border-t border-white/10 bg-[#04070d] py-24 lg:py-36">
      <div className="mx-auto max-w-7xl px-6 sm:px-10">
        <div data-cine-reveal className="mb-12 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl space-y-4">
            <p className="inline-flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.22em] text-sky-400">
              <Search className="h-3.5 w-3.5" />
              2.6× Refracting Optical Loupe
            </p>
            <h2 className="font-[family-name:var(--font-display)] text-3xl font-medium tracking-[-0.025em] text-white sm:text-5xl">
              Inspect every sub-RPE mound up close.
            </h2>
            <p className="text-base leading-relaxed text-slate-400">
              Move your pointer or touch across the plate to glide a magnified optical lens with
              micrometer crosshairs across illustrative SD-OCT scans and macro fundus photography.
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {MODES.map((m) => (
              <button
                key={m.code}
                type="button"
                onClick={() => setActiveCode(m.code)}
                className={`rounded-full border px-4 py-2 font-mono text-[11px] uppercase tracking-wider transition-all duration-300 ${
                  activeCode === m.code
                    ? "border-white/40 bg-white/12 text-white"
                    : "border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/25 hover:text-white"
                }`}
                style={activeCode === m.code ? { boxShadow: `inset 0 -2px 0 ${m.accent}` } : undefined}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {/* Machined Double-Bezel Hardware Frame holding the Interactive Loupe Stage */}
        <div className="bezel-outer">
          <div
            onPointerMove={updateFromEvent}
            onPointerDown={updateFromEvent}
            onPointerLeave={() => setLens((prev) => ({ ...prev, active: false }))}
            className="bezel-inner relative aspect-[16/9] w-full cursor-crosshair overflow-hidden bg-black touch-none"
          >
            <img
              src={item.image}
              alt={`${item.title} high-resolution optical reference plate`}
              className="h-full w-full object-cover select-none"
              draggable={false}
            />

            {/* Optical Magnifying Glass Lens (Liquid Glass Rim + Chromatic Shoulder) */}
            <div
              className={`pointer-events-none absolute h-44 w-44 -translate-x-1/2 -translate-y-1/2 overflow-hidden rounded-full transition-opacity duration-200 sm:h-56 sm:w-56 ${
                lens.active ? "opacity-100" : "opacity-90"
              }`}
              style={{
                left: `${lens.x}%`,
                top: `${lens.y}%`,
                backgroundImage: `url(${item.image})`,
                backgroundRepeat: "no-repeat",
                backgroundSize: `${ZOOM * 100}% ${ZOOM * 100}%`,
                backgroundPosition: `${lens.x}% ${lens.y}%`,
                boxShadow:
                  "0 22px 60px rgba(0,0,0,0.75), inset 0 0 0 2px rgba(255,255,255,0.45), inset 0 0 24px rgba(56,189,248,0.22), 0 0 0 1px rgba(56,189,248,0.35)",
              }}
            >
              {/* Delicate reticle crosshair inside magnifying glass */}
              <div className="absolute inset-0 flex items-center justify-center">
                <span className="h-px w-8 bg-sky-300/75" />
                <span className="absolute h-8 w-px bg-sky-300/75" />
              </div>
              {/* Curved top specular glass glint clipped inside the round lens */}
              <div className="absolute inset-x-8 top-2 h-7 rounded-full bg-gradient-to-b from-white/25 to-transparent blur-[1.5px]" />
              <span className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-[#020408]/85 px-2.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-sky-300">
                2.6×
              </span>
            </div>

            {/* Subtle Corner Telemetry */}
            <div className="pointer-events-none absolute bottom-4 left-4 right-4 flex flex-wrap items-end justify-between gap-3">
              <div className="rounded-xl border border-white/12 bg-[#020408]/78 px-4 py-2.5 backdrop-blur-md">
                <p className="font-mono text-[10px] uppercase tracking-widest" style={{ color: item.accent }}>
                  {item.subtitle}
                </p>
                <p className="mt-0.5 text-sm font-medium text-white">{item.title}</p>
              </div>
              <div className="hidden rounded-full border border-white/12 bg-[#020408]/78 px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-300 backdrop-blur-md sm:block">
                Illustrative Plate · Move to Magnify ({Math.round(lens.x)}%, {Math.round(lens.y)}%)
              </div>
            </div>
          </div>
        </div>

        <p className="mt-5 max-w-3xl text-sm text-slate-400">
          <span className="font-mono text-xs uppercase tracking-wider text-slate-500">Hallmark — </span>
          {item.note}
        </p>
      </div>
    </section>
  );
}
