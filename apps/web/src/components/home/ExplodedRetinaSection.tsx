"use client";

import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { Layers } from "lucide-react";
import {
  getConditionByCode,
  PRIMARY_CONDITIONS,
  RETINAL_LAYERS,
  type RetinalLayer,
} from "@/lib/content";
import { RetinalLayersScene } from "@/components/three/RetinalLayersScene";

gsap.registerPlugin(ScrollTrigger);

export function ExplodedRetinaSection() {
  const sectionRef = useRef<HTMLElement>(null);
  const [explodeFactor, setExplodeFactor] = useState(0.32);
  const [activeCode, setActiveCode] = useState("CNV");
  const [selectedLayer, setSelectedLayer] = useState<RetinalLayer | null>(
    RETINAL_LAYERS.find((l) => l.id === "RPE") ?? null,
  );
  const [manualOverride, setManualOverride] = useState(false);

  const condition = getConditionByCode(activeCode) ?? PRIMARY_CONDITIONS[0];

  useEffect(() => {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced || manualOverride || !sectionRef.current) return;

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: sectionRef.current,
        start: "top 75%",
        end: "bottom 35%",
        scrub: 0.4,
        onUpdate: (self) => {
          setExplodeFactor(Number(self.progress.toFixed(3)));
        },
      });
    }, sectionRef);

    return () => ctx.revert();
  }, [manualOverride]);

  return (
    <section
      ref={sectionRef}
      className="relative border-t border-white/10 bg-[#020408] py-24 lg:py-36"
    >
      <div className="mx-auto max-w-7xl px-6 sm:px-10">
        <div className="mb-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <p className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
              <Layers className="h-3.5 w-3.5" />
              Interactive 10-Layer Anatomy
            </p>
            <h2 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
              Inspect every retinal layer in 3D space.
            </h2>
            <p className="mt-3 text-base leading-relaxed text-slate-400">
              Scroll to separate all ten histological layers from the internal limiting membrane to
              the choroid, or click any slab to inspect micron depth and pathology involvement.
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {PRIMARY_CONDITIONS.map((c) => (
              <button
                key={c.code}
                type="button"
                onClick={() => setActiveCode(c.code)}
                className={`rounded-md border px-3.5 py-2 font-mono text-xs uppercase tracking-wider transition-colors ${
                  activeCode === c.code
                    ? "border-sky-400 bg-sky-400/15 text-sky-200"
                    : "border-slate-700 bg-slate-900/50 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                }`}
              >
                {c.code}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="bezel-outer lg:col-span-8">
            <div className="bezel-inner relative h-[440px] overflow-hidden bg-[#04070d] sm:h-[540px]">
              <RetinalLayersScene
                explodeFactor={explodeFactor}
                activeCondition={activeCode}
                affectedLayers={condition.affected_layers}
                selectedLayerId={selectedLayer?.id ?? null}
                onSelectLayer={setSelectedLayer}
              />
              <div className="pointer-events-none absolute top-4 left-4 rounded-full border border-white/12 bg-[#020408]/78 px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-300 backdrop-blur">
                Drag to orbit · Scroll or slide to separate
              </div>
              <div className="absolute right-4 bottom-4 left-4 flex items-center gap-4 rounded-full border border-white/12 bg-[#020408]/82 px-5 py-3 backdrop-blur">
                <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Separation
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={explodeFactor}
                  onChange={(e) => {
                    setManualOverride(true);
                    setExplodeFactor(Number(e.target.value));
                  }}
                  aria-label="Retinal layer separation"
                  className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-white/15 accent-sky-400"
                />
                <span className="w-10 text-right font-mono text-xs tabular-nums text-sky-300">
                  {Math.round(explodeFactor * 100)}%
                </span>
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-4 lg:col-span-4">
            <div className="glass-panel rounded-2xl p-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                  Active Condition
                </span>
                <span
                  className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-medium"
                  style={{
                    color: condition.accent_hex,
                    backgroundColor: `${condition.accent_hex}1a`,
                  }}
                >
                  {condition.urgency_label}
                </span>
              </div>
              <h3 className="mt-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
                {condition.name}
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{condition.summary}</p>
            </div>

            <div className="glass-panel flex-1 rounded-2xl p-5">
              <p className="font-mono text-[11px] uppercase tracking-widest text-slate-500">
                Selected Layer Readout
              </p>
              {selectedLayer ? (
                <div className="mt-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-lg font-semibold text-white">
                      {selectedLayer.id}
                    </span>
                    <span className="font-mono text-xs tabular-nums text-sky-300">
                      {selectedLayer.depth_um} µm depth · {selectedLayer.thickness_um} µm
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-slate-200">{selectedLayer.name}</p>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">
                    {selectedLayer.description}
                  </p>
                </div>
              ) : (
                <p className="mt-3 text-sm text-slate-400">Click any 3D layer slab to inspect it.</p>
              )}

              <div className="mt-5 grid grid-cols-5 gap-1.5">
                {RETINAL_LAYERS.map((layer) => {
                  const active = selectedLayer?.id === layer.id;
                  const impacted = condition.affected_layers.includes(layer.id);
                  return (
                    <button
                      key={layer.id}
                      type="button"
                      onClick={() => setSelectedLayer(layer)}
                      className={`rounded border px-1 py-1.5 font-mono text-[10px] transition-colors ${
                        active
                          ? "border-sky-400 bg-sky-400/20 text-white"
                          : impacted
                            ? "border-amber-400/50 bg-amber-400/10 text-amber-200"
                            : "border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {layer.id}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
