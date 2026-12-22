import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { CinematicMotionScope } from "@/components/home/CinematicMotionScope";
import { ExplodedRetinaSection } from "@/components/home/ExplodedRetinaSection";
import { LaserEyeHero } from "@/components/home/LaserEyeHero";
import { OpticalDiveSequence } from "@/components/home/OpticalDiveSequence";
import { OpticalLoupeInspector } from "@/components/home/OpticalLoupeInspector";
import { PatientVisionSimulator } from "@/components/home/PatientVisionSimulator";
import { AUDIT_BASELINE, V2_BENCHMARKS } from "@/lib/content";

export default function HomePage() {
  const activeRun =
    V2_BENCHMARKS.runs.find((r) => r.active_production) ?? V2_BENCHMARKS.runs[0];

  return (
    <CinematicMotionScope>
      <div className="bg-[#020408]">
        {/* 1. Full-Bleed Real-Eye to Anatomical Cutaway WebGL GLSL Laser Reveal */}
        <LaserEyeHero />

        {/* 2. Human Emotional Anchor — Asymmetric Documentary Pairing */}
        <section className="relative border-t border-white/10 bg-[#020408] py-24 lg:py-36">
          <div className="mx-auto max-w-7xl px-6 sm:px-10">
            <div data-cine-reveal className="mb-14 max-w-3xl space-y-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-teal-400">
                Why Early Screening Matters
              </p>
              <h2 className="font-[family-name:var(--font-display)] text-3xl font-medium leading-[1.06] tracking-[-0.025em] text-white sm:text-5xl">
                Central sight changes quietly long before morning text starts to bend.
              </h2>
            </div>

            <div className="grid items-end gap-8 lg:grid-cols-12">
              <div data-cine-clip className="bezel-outer lg:col-span-7">
                <div className="bezel-inner relative overflow-hidden">
                  <img
                    src="/images/clinic-patient-hope.jpg"
                    alt="Older woman reading a morning newspaper effortlessly beside a sunlit café window"
                    className="aspect-[16/10] w-full object-cover"
                  />
                  <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#020408]/85 via-[#020408]/20 to-transparent p-6">
                    <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-amber-300">
                      Everyday Acuity · What Screening Protects
                    </p>
                  </div>
                </div>
              </div>

              <div className="space-y-6 lg:col-span-5">
                <div data-cine-clip className="bezel-outer">
                  <img
                    src="/images/clinic-oct-exam.jpg"
                    alt="Ophthalmologist conducting a non-contact spectral-domain OCT retinal examination"
                    className="bezel-inner aspect-[16/10] w-full object-cover"
                  />
                </div>
                <p data-cine-reveal className="text-sm leading-relaxed text-slate-400">
                  A 2-second non-contact SD-OCT capture resolves sub-RPE drusen and intraretinal
                  fluid years before irreversible foveal damage. RetinaScope AI pairs transparent
                  zero-leakage evaluation with real-time anatomical heatmaps so every prediction
                  can be visually audited.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* 3. Scroll-Scrubbed Pinned Optical Depth Dive (0 mm -> 24 mm -> SD-OCT) */}
        <OpticalDiveSequence />

        {/* 4. Dual-Mode Patient Perspective Vision Simulator (Gaze Scotoma + Split Slider) */}
        <PatientVisionSimulator />

        {/* 5. Interactive 2.6× Refracting Optical Loupe over SD-OCT & Fundus Macro */}
        <OpticalLoupeInspector />

        {/* 6. Cellular-Textured 10-Layer Interactive 3D Retinal Histology */}
        <ExplodedRetinaSection />

        {/* 7. Restrained Typographic Benchmark Proof (Zero Boxed Card Clutter) */}
        <section className="border-t border-white/10 bg-[#04070d] py-24 lg:py-36">
          <div className="mx-auto max-w-7xl px-6 sm:px-10">
            <div data-cine-reveal className="flex flex-col justify-between gap-8 lg:flex-row lg:items-end">
              <div className="max-w-2xl space-y-4">
                <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-sky-400">
                  Verified Benchmarks · Zero Leakage
                </p>
                <h2 className="font-[family-name:var(--font-display)] text-3xl font-medium tracking-[-0.025em] text-white sm:text-5xl">
                  Tested across 4,227 unseen scans &amp; two external scanner vendors.
                </h2>
              </div>
              <Link
                href="/benchmarks"
                className="group inline-flex h-12 w-max shrink-0 items-center gap-3 rounded-full border border-white/20 bg-white/[0.04] py-1.5 pr-1.5 pl-5 text-sm font-medium text-white backdrop-blur transition-colors hover:border-white/40"
              >
                <span>Full Audit &amp; Cohorts</span>
                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white/10 text-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5">
                  <ArrowUpRight className="h-4 w-4" />
                </span>
              </Link>
            </div>

            <div className="mt-16 grid gap-10 border-t border-white/10 pt-12 sm:grid-cols-2 lg:grid-cols-4">
              <div data-cine-reveal>
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
                  Kermany Test Acc · n=4,227
                </p>
                <p className="mt-3 font-[family-name:var(--font-display)] text-5xl font-medium tabular-nums text-white">
                  {(activeRun.test_accuracy * 100).toFixed(2)}%
                </p>
                <p className="mt-2 text-xs text-slate-400">
                  0 patient or SHA-256 overlaps · AUROC {activeRun.auroc_macro_ovr.toFixed(5)}
                </p>
              </div>
              <div data-cine-reveal>
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
                  Unseen DRUSEN Recall
                </p>
                <p className="mt-3 font-[family-name:var(--font-display)] text-5xl font-medium tabular-nums text-amber-300">
                  {activeRun.drusen_recall !== null ? `${(activeRun.drusen_recall * 100).toFixed(1)}%` : "—"}
                </p>
                <p className="mt-2 text-xs text-slate-400">
                  12 / 954 cleared as NORMAL (vs {AUDIT_BASELINE.test_summary.diseased_cleared_as_normal} legacy misses)
                </p>
              </div>
              <div data-cine-reveal>
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
                  External OCTDL2024 · n=353
                </p>
                <p className="mt-3 font-[family-name:var(--font-display)] text-5xl font-medium tabular-nums text-teal-300">
                  97.5%
                </p>
                <p className="mt-2 text-xs text-slate-400">
                  AMD caught · 100% DR · 100% NORMAL specificity
                </p>
              </div>
              <div data-cine-reveal>
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">
                  External OCTID · n=572
                </p>
                <p className="mt-3 font-[family-name:var(--font-display)] text-5xl font-medium tabular-nums text-sky-300">
                  98.2%
                </p>
                <p className="mt-2 text-xs text-slate-400">
                  AMD caught · 96.3% DR · Zeiss Cirrus HD-OCT
                </p>
              </div>
            </div>

            <p className="mt-10 max-w-3xl text-xs leading-relaxed text-amber-200/80">
              Honest scientific caveat: {V2_BENCHMARKS.scientific_caveat}
            </p>
          </div>
        </section>

        {/* 8. Full-Bleed Final Clinical Workstation CTA */}
        <section className="relative overflow-hidden border-t border-white/10 py-28 lg:py-40">
          <img
            src="/images/clinical-workstation.jpg"
            alt="Ophthalmic research workstation at dusk displaying retinal OCT waveforms"
            className="absolute inset-0 h-full w-full object-cover opacity-38"
          />
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-[linear-gradient(90deg,#020408_0%,rgba(2,4,8,0.88)_45%,rgba(2,4,8,0.45)_100%)]"
          />
          <div data-cine-reveal className="relative z-10 mx-auto max-w-7xl px-6 sm:px-10">
            <div className="max-w-xl space-y-6">
              <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-sky-400">
                Live Serverless Inference · Zero Disk Writes
              </p>
              <h2 className="font-[family-name:var(--font-display)] text-4xl font-medium leading-[1.04] tracking-[-0.03em] text-white sm:text-5xl">
                Upload any B-scan. Inspect its live heatmap in 3D.
              </h2>
              <p className="text-base leading-relaxed text-slate-300">
                Decoded strictly in memory with magic-byte verification, retinal-band ROI cropping,
                calibrated probabilities, pure-NumPy CAM activation overlays, and PDF exports.
              </p>
              <div className="flex flex-wrap items-center gap-4 pt-2">
                <Link
                  href="/studio"
                  className="group inline-flex h-13 items-center gap-4 rounded-full bg-white py-1.5 pr-1.5 pl-6 text-sm font-semibold text-[#020408] transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] hover:scale-[1.02]"
                >
                  <span>Open Diagnostic Studio</span>
                  <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[#020408] text-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5">
                    <ArrowUpRight className="h-4 w-4" />
                  </span>
                </Link>
                <Link
                  href="/research"
                  className="inline-flex h-13 items-center rounded-full border border-white/25 bg-[#020408]/50 px-6 text-sm font-medium text-white backdrop-blur hover:border-white/50"
                >
                  Architecture &amp; API Docs
                </Link>
              </div>
            </div>
          </div>
        </section>
      </div>
    </CinematicMotionScope>
  );
}
