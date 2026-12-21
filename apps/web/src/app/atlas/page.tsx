"use client";

import { useState } from "react";
import { BookOpen, Layers } from "lucide-react";
import { CONDITIONS, getConditionByCode, type RetinalLayer } from "@/lib/content";
import { RetinalLayersScene } from "@/components/three/RetinalLayersScene";

export default function AtlasPage() {
  const [selectedCode, setSelectedCode] = useState("CNV");
  const [explode, setExplode] = useState(0.5);
  const [selectedLayer, setSelectedLayer] = useState<RetinalLayer | null>(null);
  const condition = getConditionByCode(selectedCode) ?? CONDITIONS[0];

  return (
    <div className="min-h-screen bg-[#05080f] pt-24 pb-20">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="mb-10 max-w-3xl">
          <p className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
            <BookOpen className="h-3.5 w-3.5" />
            Interactive 3D Disease Atlas
          </p>
          <h1 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
            Eight retinal pathologies mapped to anatomical depth.
          </h1>
          <p className="mt-3 text-base text-slate-400">
            Covering the four primary Kermany OCT2017 classes plus four expansion phenotypes from
            OCTID and OCTDL.
          </p>
        </div>

        <div className="mb-6 flex flex-wrap gap-2">
          {CONDITIONS.map((c) => (
            <button
              key={c.code}
              type="button"
              onClick={() => {
                setSelectedCode(c.code);
                setSelectedLayer(null);
              }}
              className={`rounded-md border px-3.5 py-2 font-mono text-xs uppercase tracking-wider transition-colors ${
                c.code === selectedCode
                  ? "border-sky-400 bg-sky-400/15 text-white"
                  : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-600 hover:text-slate-200"
              }`}
            >
              {c.code}
              {c.dataset_group !== "primary-4class" && (
                <span className="ml-1.5 text-[9px] text-teal-400">EXT</span>
              )}
            </button>
          ))}
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-7">
            <div className="glass-panel relative h-[440px] overflow-hidden rounded-2xl">
              <RetinalLayersScene
                explodeFactor={explode}
                activeCondition={condition.code}
                affectedLayers={condition.affected_layers}
                selectedLayerId={selectedLayer?.id ?? null}
                onSelectLayer={setSelectedLayer}
              />
              <div className="absolute right-4 bottom-4 left-4 flex items-center gap-3 rounded-lg border border-slate-700/70 bg-[#05080f]/85 px-4 py-2.5">
                <Layers className="h-3.5 w-3.5 text-sky-400" />
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={explode}
                  onChange={(e) => setExplode(Number(e.target.value))}
                  aria-label="Layer explosion slider"
                  className="h-1.5 flex-1 accent-sky-400"
                />
                <span className="font-mono text-xs tabular-nums text-sky-300">
                  {Math.round(explode * 100)}%
                </span>
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-slate-800 bg-black">
              <img
                src={condition.sample_image}
                alt={`${condition.name} illustrative SD-OCT reference plate`}
                className="aspect-[16/9] w-full object-cover"
              />
            </div>
          </div>

          <div className="space-y-5 lg:col-span-5">
            <div className="glass-panel rounded-2xl p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-xs uppercase tracking-widest text-slate-500">
                  {condition.datasets.join(" · ")}
                </span>
                <span
                  className="rounded-full px-3 py-1 font-mono text-[11px]"
                  style={{
                    color: condition.accent_hex,
                    backgroundColor: `${condition.accent_hex}1a`,
                  }}
                >
                  {condition.urgency_label}
                </span>
              </div>
              <h2 className="mt-3 font-[family-name:var(--font-display)] text-2xl font-semibold text-white">
                {condition.name}
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">{condition.summary}</p>

              <div className="mt-6">
                <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                  OCT Imaging Hallmarks
                </p>
                <ul className="mt-3 space-y-2 text-sm text-slate-300">
                  {condition.oct_hallmarks.map((h) => (
                    <li key={h} className="flex gap-2">
                      <span style={{ color: condition.accent_hex }}>▸</span>
                      <span>{h}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="glass-panel rounded-2xl p-6">
              <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                Clinical Pathway &amp; Monitoring
              </p>
              <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
                {[...condition.guidance.clinical_pathway, ...condition.guidance.monitoring].map(
                  (line) => (
                    <li key={line} className="flex gap-2">
                      <span className="text-sky-400">•</span>
                      <span>{line}</span>
                    </li>
                  ),
                )}
              </ul>
              <div className="mt-5 border-t border-slate-800 pt-4">
                <p className="font-mono text-[10px] uppercase tracking-widest text-slate-500">
                  References
                </p>
                <ul className="mt-2 space-y-1 text-[11px] text-slate-400">
                  {condition.references.map((ref) => (
                    <li key={ref.title}>
                      {ref.title} — <span className="text-slate-500">{ref.source}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
