"use client";

import { useState } from "react";
import { ScanLine } from "lucide-react";

const VENDORS = [
  {
    id: "heidelberg",
    name: "Heidelberg Spectralis",
    nativeSize: "1024 × 496 px (2.06 : 1)",
    wavelength: "870 nm SD-OCT",
    note: "Primary source geometry in Kermany OCT2017. Naive 256×256 squishing compresses horizontal drusen width by 4×.",
  },
  {
    id: "zeiss",
    name: "Zeiss Cirrus HD-OCT",
    nativeSize: "1536 × 496 px (3.10 : 1)",
    wavelength: "840 nm SD-OCT",
    note: "Ultra-wide raster B-scans carry higher dark vitreous margin ratios; retinal-band ROI cropping boosts effective pixel density.",
  },
  {
    id: "topcon",
    name: "Topcon DRI OCT Triton",
    nativeSize: "1024 × 992 px (1.03 : 1)",
    wavelength: "1050 nm Swept-Source",
    note: "Deeper choroidal penetration changes speckle grain profile — handled via multiplicative speckle & contrast augmentation.",
  },
  {
    id: "optovue",
    name: "Optovue Avanti / OCTID",
    nativeSize: "512 × 1024 px",
    wavelength: "840 nm SD-OCT",
    note: "External domain benchmark ensuring generalization across non-Kermany raster framing and rare macular holes.",
  },
];

export function HardwareInteroperabilitySection() {
  const [selected, setSelected] = useState(VENDORS[0]);

  return (
    <section className="relative overflow-hidden border-t border-slate-800/80 bg-[#05080f] py-20 lg:py-28">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="grid items-center gap-12 lg:grid-cols-12">
          <div data-cine-reveal className="space-y-6 lg:col-span-5">
            <p className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.2em] text-teal-400">
              <ScanLine className="h-3.5 w-3.5" />
              Vendor-Agnostic Geometry
            </p>
            <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Built for real multi-device OCT clinics.
            </h2>
            <p className="text-sm leading-relaxed text-slate-400">
              Our forensic audit proved why models trained on raw squished frames miss subtle
              DRUSEN: B-scans span aspect ratios from <code className="font-mono text-sky-300">1.0:1</code> to{" "}
              <code className="font-mono text-sky-300">3.1:1</code>. Aspect-preserving retinal ROI
              cropping keeps micro-drusen geometry intact before classification.
            </p>

            <div className="grid grid-cols-2 gap-2">
              {VENDORS.map((v) => (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => setSelected(v)}
                  className={`rounded-lg border px-3 py-2.5 text-left text-xs font-medium transition-colors ${
                    selected.id === v.id
                      ? "border-teal-400/70 bg-teal-400/10 text-white"
                      : "border-slate-800 bg-slate-900/40 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {v.name}
                </button>
              ))}
            </div>

            <div className="glass-panel rounded-xl p-4">
              <div className="flex flex-wrap justify-between gap-2 font-mono text-[11px]">
                <span className="text-teal-300">{selected.nativeSize}</span>
                <span className="text-slate-400">{selected.wavelength}</span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-300">{selected.note}</p>
            </div>
          </div>

          <div className="lg:col-span-7">
            <div data-cine-clip className="overflow-hidden rounded-2xl border border-slate-800">
              <img
                src="/images/spatial-consultation.jpg"
                alt="Clinician examining a backlit translucent glass retinal OCT cross-section plate inside a dark studio imaging suite"
                className="aspect-[16/9] w-full object-cover"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
