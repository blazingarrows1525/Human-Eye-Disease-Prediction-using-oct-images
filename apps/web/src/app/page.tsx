import Link from "next/link";
import {
  ArrowRight,
  Cpu,
  Database,
  ScanEye,
  ShieldCheck,
} from "lucide-react";
import { AttentionScrubber } from "@/components/home/AttentionScrubber";
import { CinematicMotionScope } from "@/components/home/CinematicMotionScope";
import { ExplodedRetinaSection } from "@/components/home/ExplodedRetinaSection";
import { HardwareInteroperabilitySection } from "@/components/home/HardwareInteroperabilitySection";
import { HeroShowcase } from "@/components/home/HeroShowcase";
import { OpticalJourneySection } from "@/components/home/OpticalJourneySection";
import { PatientVisionSimulator } from "@/components/home/PatientVisionSimulator";
import { AUDIT_BASELINE, V2_BENCHMARKS } from "@/lib/content";

const UPGRADE_PILLARS = [
  {
    icon: Cpu,
    title: "Broken Keras 2.15 → PyTorch + ONNX",
    metric: "10 Backbones",
    detail:
      "Replaced the un-loadable Keras 2.15 archive and 1,000-class softmax bottleneck with timm ConvNeXt, SwinV2, EVA-02, DINOv2, and RETFound OCT pipelines.",
  },
  {
    icon: Database,
    title: "Unverified Split → Zero-Leakage Manifest",
    metric: "StratifiedGroupKFold",
    detail:
      "Enforces patient-ID grouping plus SHA-256 and perceptual dHash deduplication across Kermany OCT2017, OCTDL, and OCTID.",
  },
  {
    icon: ShieldCheck,
    title: "Temp-File Race → Hardened In-Memory API",
    metric: "0 Disk Writes",
    detail:
      "FastAPI verifies magic bytes, strips EXIF, enforces decompression-bomb guards, energy/entropy OOD gating, and ReportLab PDF exports.",
  },
  {
    icon: ScanEye,
    title: "Flat argmax → Explainable 3D Diagnostics",
    metric: "Grad-CAM++ · WebGL",
    detail:
      "Delivers calibrated probabilities, recall-first urgent referral thresholds, GPU 3D topography elevation meshes, and interactive layer anatomy.",
  },
];

export default function HomePage() {
  const activeRun =
    V2_BENCHMARKS.runs.find((r) => r.active_production) ?? V2_BENCHMARKS.runs[0];

  return (
    <CinematicMotionScope>
      <div className="bg-[#04070d]">
        {/* 1. Full-Viewport Photorealistic 3D Eye Showcase */}
        <HeroShowcase />

        {/* 2. Documentary Real-Clinic Story Reveal Band */}
        <section className="relative border-t border-slate-800/80 bg-[#04070d] py-20 lg:py-28">
          <div className="mx-auto grid max-w-7xl items-center gap-12 px-5 sm:px-8 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <div
                data-cine-clip
                className="relative overflow-hidden rounded-2xl border border-slate-800/90 shadow-2xl"
              >
                <img
                  src="/images/clinic-oct-exam.jpg"
                  alt="Ophthalmologist conducting a real-world spectral-domain OCT retinal scan with a patient inside a quiet clinical room"
                  className="aspect-[16/9] w-full object-cover"
                />
                <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#04070d]/90 via-[#04070d]/35 to-transparent p-5">
                  <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-sky-300">
                    Clinical Reality · 2-Second Non-Invasive Capture
                  </p>
                </div>
              </div>
            </div>

            <div data-cine-reveal className="space-y-5 lg:col-span-5">
              <p className="font-mono text-xs uppercase tracking-[0.2em] text-teal-400">
                Why Sub-Micron Screening Matters
              </p>
              <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                Early macular change is silent until central sight fades.
              </h2>
              <p className="text-base leading-relaxed text-slate-400">
                Subtle sub-RPE drusen mounds and early intraretinal edema appear on SD-OCT years
                before patients notice wavy doorframes. RetinaScope AI pairs transparent deep-learning
                research pipelines with photorealistic patient education so every pixel is easy to
                understand and audit.
              </p>
              <div className="grid grid-cols-2 gap-4 border-t border-slate-800/80 pt-5 font-mono">
                <div>
                  <p className="text-2xl font-semibold tabular-nums text-amber-300">
                    {AUDIT_BASELINE.test_summary.diseased_cleared_as_normal}
                  </p>
                  <p className="text-[11px] uppercase tracking-wider text-slate-500">
                    Legacy False-Normals
                  </p>
                </div>
                <div>
                  <p className="text-2xl font-semibold tabular-nums text-teal-300">
                    ~2 sec
                  </p>
                  <p className="text-[11px] uppercase tracking-wider text-slate-500">
                    Non-Contact B-Scan
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 3. Real-Life Patient Perspective Vision Simulator */}
        <PatientVisionSimulator />

        {/* 4. Macro Slit-Lamp Optical Journey Hotspots */}
        <OpticalJourneySection />

        {/* 5. Scroll-Driven Exploded 10-Layer 3D Retina */}
        <ExplodedRetinaSection />

        {/* 6. Multi-Vendor OCT Geometry Interoperability */}
        <HardwareInteroperabilitySection />

        {/* 7. Interactive OCT Biomarker Attention Scrubber */}
        <section className="border-t border-slate-800/80 bg-[#060a14] py-20 lg:py-28">
          <div className="mx-auto max-w-7xl px-5 sm:px-8">
            <div data-cine-reveal className="mb-10 max-w-2xl">
              <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
                Explainability Preview
              </p>
              <h2 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                Compare raw B-scans with targeted anatomical focus.
              </h2>
              <p className="mt-3 text-base text-slate-400">
                Drag the divider to preview how Grad-CAM++ saliency regions highlight subretinal
                membranes, intraretinal cysts, and drusen mounds. Live Grad-CAM++ overlays run
                automatically inside the Diagnostic Studio.
              </p>
            </div>
            <AttentionScrubber />
          </div>
        </section>

        {/* 8. Full-Bleed Ultra-Widefield Fundus & Architecture Band */}
        <section className="relative overflow-hidden border-t border-slate-800/80 bg-[#04070d] py-20 lg:py-28">
          <div className="mx-auto max-w-7xl px-5 sm:px-8">
            <div
              data-cine-clip
              className="relative mb-14 overflow-hidden rounded-2xl border border-slate-800/90"
            >
              <img
                data-cine-parallax="10"
                src="/images/retinal-fundus-macro.jpg"
                alt="Ultra-widefield retinal fundus macro photograph showing optic disc, branching retinal vessels, and central macula"
                className="aspect-[21/9] w-full scale-110 object-cover"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-[#04070d] via-[#04070d]/30 to-transparent" />
              <div className="absolute right-6 bottom-6 left-6 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-amber-300">
                    Posterior Pole · En-Face Macro Grounding
                  </p>
                  <h2 className="mt-1 font-[family-name:var(--font-display)] text-2xl font-semibold text-white sm:text-4xl">
                    Built to scale beyond a notebook demo.
                  </h2>
                </div>
                <Link
                  href="/benchmarks"
                  className="inline-flex h-10 shrink-0 items-center gap-2 rounded-md border border-slate-600/80 bg-[#04070d]/75 px-4 font-mono text-xs uppercase tracking-wider text-sky-300 backdrop-blur hover:border-sky-400 hover:text-white"
                >
                  Inspect Full Benchmarks
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>

            <div className="grid gap-8 lg:grid-cols-12 lg:items-start">
              <div className="grid gap-4 sm:grid-cols-2 lg:col-span-8">
                {UPGRADE_PILLARS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <div
                      key={item.title}
                      data-cine-reveal
                      className="rounded-xl border border-slate-800/90 bg-[#0b1120]/70 p-5 transition-colors hover:border-sky-400/35"
                    >
                      <div className="flex items-center justify-between">
                        <Icon className="h-5 w-5 text-sky-300" />
                        <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                          {item.metric}
                        </span>
                      </div>
                      <h3 className="mt-4 font-[family-name:var(--font-display)] text-base font-semibold text-white">
                        {item.title}
                      </h3>
                      <p className="mt-2 text-xs leading-relaxed text-slate-400">{item.detail}</p>
                    </div>
                  );
                })}
              </div>

              {/* Honest Live Benchmark Snapshot */}
              <div data-cine-reveal className="glass-panel rounded-2xl p-6 lg:col-span-4">
                <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-teal-400">
                  Deployed Baseline Snapshot
                </p>
                <h3 className="mt-2 font-[family-name:var(--font-display)] text-lg font-semibold text-white">
                  {activeRun.label}
                </h3>
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  {activeRun.family} · {activeRun.params_m}M params
                </p>
                <div className="mt-5 grid grid-cols-2 gap-3 font-mono">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                    <span className="block text-[10px] uppercase text-slate-500">Unseen Test n</span>
                    <span className="text-lg font-semibold tabular-nums text-white">
                      {V2_BENCHMARKS.split_audit.test_images.toLocaleString()}
                    </span>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                    <span className="block text-[10px] uppercase text-slate-500">DRUSEN Recall</span>
                    <span className="text-lg font-semibold tabular-nums text-amber-300">
                      {activeRun.drusen_recall !== null ? `${(activeRun.drusen_recall * 100).toFixed(1)}%` : "—"}
                    </span>
                  </div>
                </div>
                <p className="mt-4 text-xs leading-relaxed text-amber-200/90">
                  {V2_BENCHMARKS.scientific_caveat}
                </p>
                <Link
                  href="/benchmarks"
                  className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-sky-300 hover:text-sky-200"
                >
                  Open full forensic audit &amp; leaderboard
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* 9. Final Editorial Clinical Workstation CTA */}
        <section className="relative overflow-hidden border-t border-slate-800/80 py-24 lg:py-32">
          <img
            src="/images/clinical-workstation.jpg"
            alt="Ophthalmic research workstation at dusk displaying monochrome retinal waveforms"
            className="absolute inset-0 h-full w-full object-cover opacity-40"
          />
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-gradient-to-r from-[#04070d] via-[#04070d]/85 to-[#04070d]/55"
          />
          <div data-cine-reveal className="relative z-10 mx-auto max-w-7xl px-5 sm:px-8">
            <div className="max-w-xl space-y-5">
              <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
                Ready for Inspection
              </p>
              <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
                Test your own OCT B-scan in 3D right now.
              </h2>
              <p className="text-base leading-relaxed text-slate-300">
                Upload any scan to validate image integrity in memory, inspect side-by-side 2D
                B-scans and GPU luminance topography meshes, and export a structured research PDF.
              </p>
              <div className="flex flex-wrap gap-3 pt-2">
                <Link
                  href="/studio"
                  className="inline-flex h-12 items-center gap-2 rounded-md bg-sky-400 px-6 text-sm font-semibold text-slate-950 hover:bg-sky-300"
                >
                  Open Diagnostic Studio
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  href="/research"
                  className="inline-flex h-12 items-center gap-2 rounded-md border border-slate-500/80 bg-[#04070d]/60 px-6 text-sm font-medium text-white backdrop-blur hover:border-white"
                >
                  Read Pipeline &amp; API Docs
                </Link>
              </div>
            </div>
          </div>
        </section>
      </div>
    </CinematicMotionScope>
  );
}
