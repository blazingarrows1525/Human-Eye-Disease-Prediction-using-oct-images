"use client";

import { useState } from "react";
import { PRIMARY_CONDITIONS } from "@/lib/content";

const HIGHLIGHT_ZONES: Record<string, string> = {
  NORMAL: "radial-gradient(ellipse 38% 18% at 50% 56%, rgba(20, 184, 166, 0.42), transparent 70%)",
  CNV: "radial-gradient(ellipse 26% 24% at 50% 62%, rgba(251, 113, 133, 0.72), rgba(245, 158, 11, 0.35) 55%, transparent 78%)",
  DME: "radial-gradient(ellipse 34% 30% at 50% 52%, rgba(56, 189, 248, 0.68), rgba(245, 158, 11, 0.28) 60%, transparent 80%)",
  DRUSEN:
    "radial-gradient(ellipse 14% 12% at 32% 62%, rgba(245, 158, 11, 0.78), transparent 75%), radial-gradient(ellipse 12% 10% at 50% 62%, rgba(245, 158, 11, 0.65), transparent 75%), radial-gradient(ellipse 14% 12% at 69% 62%, rgba(245, 158, 11, 0.78), transparent 75%)",
};

export function AttentionScrubber() {
  const [selectedCode, setSelectedCode] = useState("CNV");
  const [split, setSplit] = useState(52);
  const condition = PRIMARY_CONDITIONS.find((c) => c.code === selectedCode) ?? PRIMARY_CONDITIONS[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Select OCT pathology">
          {PRIMARY_CONDITIONS.map((c) => {
            const active = c.code === selectedCode;
            return (
              <button
                key={c.code}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSelectedCode(c.code)}
                className={`rounded-md border px-3.5 py-2 font-mono text-xs uppercase tracking-wider transition-colors ${
                  active
                    ? "border-sky-400/70 bg-sky-400/15 text-sky-200"
                    : "border-slate-700/80 bg-slate-900/50 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                }`}
              >
                {c.code}
              </button>
            );
          })}
        </div>
        <span className="font-mono text-[11px] uppercase tracking-wider text-amber-300/90">
          Illustrative Anatomical Highlight · Not Live Model Output
        </span>
      </div>

      <div className="relative aspect-[16/9] w-full overflow-hidden rounded-xl border border-slate-700/70 bg-black">
        {/* Raw grayscale reference scan */}
        <img
          src={condition.sample_image}
          alt={`${condition.name} illustrative SD-OCT reference scan`}
          className="h-full w-full object-cover"
        />

        {/* Clipped biomarker highlight layer */}
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            clipPath: `inset(0 ${100 - split}% 0 0)`,
          }}
        >
          <img
            src={condition.sample_image}
            alt=""
            className="h-full w-full object-cover brightness-105 contrast-110"
          />
          <div
            className="absolute inset-0 mix-blend-screen"
            style={{ background: HIGHLIGHT_ZONES[condition.code] ?? HIGHLIGHT_ZONES.NORMAL }}
          />
        </div>

        {/* Vertical divider line */}
        <div
          className="pointer-events-none absolute inset-y-0 w-px bg-sky-300 shadow-[0_0_16px_rgba(56,189,248,0.9)]"
          style={{ left: `${split}%` }}
        >
          <div className="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-sky-300 bg-[#05080f]/90 font-mono text-xs text-sky-200">
            ↔
          </div>
        </div>

        {/* Corner HUD labels */}
        <div className="pointer-events-none absolute top-4 left-4 rounded bg-[#05080f]/80 px-2.5 py-1 font-mono text-[11px] uppercase tracking-wider text-sky-300">
          Biomarker Focus · {condition.code}
        </div>
        <div className="pointer-events-none absolute top-4 right-4 rounded bg-[#05080f]/80 px-2.5 py-1 font-mono text-[11px] uppercase tracking-wider text-slate-300">
          Raw SD-OCT Reference
        </div>

        <input
          type="range"
          min={5}
          max={95}
          value={split}
          onChange={(e) => setSplit(Number(e.target.value))}
          aria-label="Drag to compare biomarker focus and raw OCT scan"
          className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
        />
      </div>

      <div className="grid gap-4 rounded-xl border border-slate-800 bg-slate-900/40 p-5 sm:grid-cols-3">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">Pathology</p>
          <p className="mt-1 font-medium text-white">{condition.name}</p>
        </div>
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">Affected Layers</p>
          <p className="mt-1 font-mono text-sm text-sky-300">
            {condition.affected_layers.length > 0 ? condition.affected_layers.join(" · ") : "None (Intact)"}
          </p>
        </div>
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">Triage Tier</p>
          <p className="mt-1 font-medium" style={{ color: condition.accent_hex }}>
            {condition.urgency_label}
          </p>
        </div>
      </div>
    </div>
  );
}
