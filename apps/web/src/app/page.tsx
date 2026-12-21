import Link from "next/link";
import {
  ArrowRight,
  Cpu,
  Database,
  ScanEye,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { AttentionScrubber } from "@/components/home/AttentionScrubber";
import { ExplodedRetinaSection } from "@/components/home/ExplodedRetinaSection";
import { HeroEyeScene } from "@/components/three/HeroEyeScene";
import { AUDIT_BASELINE } from "@/lib/content";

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
      "FastAPI backend verifies magic bytes, strips EXIF, enforces decompression-bomb guards, energy/entropy OOD gating, and ReportLab PDF exports.",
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
  return (
    <div className="bg-[#05080f]">
      {/* 1. Full-Viewport 3D Hero */}
      <section className="optical-grid relative flex min-h-screen items-center overflow-hidden pt-16">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_72%_48%,rgba(56,189,248,0.14),transparent_44%)]"
        />

        <div className="relative z-10 mx-auto grid w-full max-w-7xl items-center gap-8 px-5 py-12 sm:px-8 lg:grid-cols-12 lg:py-0">
          <div className="space-y-6 lg:col-span-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-sky-400/25 bg-sky-400/10 px-3.5 py-1.5 font-mono text-[11px] uppercase tracking-widest text-sky-300">
              <Sparkles className="h-3.5 w-3.5" />
              Retinal OCT Research Platform · v2.0
            </div>

            <h1 className="font-[family-name:var(--font-display)] text-4xl font-semibold leading-[1.06] tracking-tight text-white sm:text-6xl lg:text-[64px]">
              Precision OCT analysis, rebuilt from the retina up.
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-slate-300 sm:text-lg">
              Interactive 3D macular anatomy, GPU retinal topography, hardened FastAPI inference,
              and a PyTorch backbone ladder spanning ConvNeXt, SwinV2, EVA-02, DINOv2, and RETFound.
            </p>

            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                href="/studio"
                className="inline-flex h-12 items-center gap-2 rounded-md bg-sky-400 px-6 text-sm font-semibold text-slate-950 transition-transform hover:bg-sky-300 active:scale-[0.98]"
              >
                Launch Diagnostic Studio
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                href="/atlas"
                className="inline-flex h-12 items-center gap-2 rounded-md border border-slate-600/80 bg-slate-900/50 px-6 text-sm font-medium text-white transition-colors hover:border-slate-400 hover:bg-slate-800/70"
              >
                Explore Disease Atlas
              </Link>
            </div>

            <div className="grid max-w-lg grid-cols-3 gap-4 border-t border-slate-800/90 pt-6 font-mono">
              <div>
                <p className="text-xl font-semibold tabular-nums text-white">10</p>
                <p className="text-[11px] uppercase tracking-wider text-slate-500">3D Retinal Layers</p>
              </div>
              <div>
                <p className="text-xl font-semibold tabular-nums text-sky-300">8</p>
                <p className="text-[11px] uppercase tracking-wider text-slate-500">Atlas Conditions</p>
              </div>
              <div>
                <p className="text-xl font-semibold tabular-nums text-amber-300">
                  {AUDIT_BASELINE.test_summary.diseased_cleared_as_normal}
                </p>
                <p className="text-[11px] uppercase tracking-wider text-slate-500">Legacy False-Normal</p>
              </div>
            </div>
          </div>

          <div className="relative h-[400px] sm:h-[520px] lg:col-span-6 lg:h-[640px]">
            <HeroEyeScene />
          </div>
        </div>
      </section>

      {/* 2. Scroll-Driven Exploded 10-Layer Retina */}
      <ExplodedRetinaSection />

      {/* 3. Optical Hardware Editorial Photography Band */}
      <section className="relative border-t border-slate-800/80 bg-[#05080f] py-20 lg:py-28">
        <div className="mx-auto grid max-w-7xl items-center gap-12 px-5 sm:px-8 lg:grid-cols-12">
          <div className="overflow-hidden rounded-2xl border border-slate-800/90 lg:col-span-7">
            <img
              src="/images/hero-oct-scanner.jpg"
              alt="Precision dark-studio ophthalmic OCT optical objective lens with cyan coherence laser plane"
              className="aspect-[16/9] w-full object-cover transition-transform duration-700 hover:scale-[1.03]"
            />
          </div>
          <div className="space-y-5 lg:col-span-5">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-teal-400">
              Audit-Driven Engineering
            </p>
            <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Every decision traces back to a verified failure mode.
            </h2>
            <p className="text-base leading-relaxed text-slate-400">
              Before writing v2.0, we forensically audited the legacy Keras prototype: it crashed on
              load under Keras 3, dropped DRUSEN validation F1 to 0.00 for three epochs, and wrote
              client filenames directly to a shared temp folder. RetinaScope AI closes each gap by
              design.
            </p>
            <Link
              href="/benchmarks"
              className="inline-flex items-center gap-2 text-sm font-medium text-sky-300 hover:text-sky-200"
            >
              Inspect full forensic audit charts
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </section>

      {/* 4. Interactive OCT Attention Scrubber */}
      <section className="border-t border-slate-800/80 bg-[#060a14] py-20 lg:py-28">
        <div className="mx-auto max-w-7xl px-5 sm:px-8">
          <div className="mb-10 max-w-2xl">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
              Explainability Preview
            </p>
            <h2 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Compare raw B-scans with targeted anatomical focus.
            </h2>
            <p className="mt-3 text-base text-slate-400">
              Drag the divider to preview how Grad-CAM++ saliency regions highlight subretinal
              membranes, intraretinal cysts, and drusen mounds. Live model overlays activate
              automatically once verified checkpoints are mounted.
            </p>
          </div>
          <AttentionScrubber />
        </div>
      </section>

      {/* 5. Four Upgrade Pillars + Macro Cornea Photography */}
      <section className="border-t border-slate-800/80 bg-[#05080f] py-20 lg:py-28">
        <div className="mx-auto max-w-7xl px-5 sm:px-8">
          <div className="grid gap-10 lg:grid-cols-12 lg:items-center">
            <div className="space-y-6 lg:col-span-7">
              <p className="font-mono text-xs uppercase tracking-[0.2em] text-amber-400">
                Platform Architecture
              </p>
              <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                Built to scale beyond a notebook demo.
              </h2>
              <div className="grid gap-4 sm:grid-cols-2">
                {UPGRADE_PILLARS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <div
                      key={item.title}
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
            </div>

            <div className="overflow-hidden rounded-2xl border border-slate-800/90 lg:col-span-5">
              <img
                src="/images/macro-iris-clinical.jpg"
                alt="Extreme macro clinical photograph of a healthy human iris and cornea"
                className="aspect-[4/3] w-full object-cover transition-transform duration-700 hover:scale-[1.03]"
              />
            </div>
          </div>
        </div>
      </section>

      {/* 6. Editorial Research Lab CTA Band */}
      <section className="relative overflow-hidden border-t border-slate-800/80 py-24 lg:py-32">
        <img
          src="/images/clinical-workstation.jpg"
          alt="Ophthalmic research workstation at dusk displaying monochrome retinal waveforms"
          className="absolute inset-0 h-full w-full object-cover opacity-35"
        />
        <div
          aria-hidden="true"
          className="absolute inset-0 bg-gradient-to-r from-[#05080f] via-[#05080f]/85 to-[#05080f]/60"
        />
        <div className="relative z-10 mx-auto max-w-7xl px-5 sm:px-8">
          <div className="max-w-xl space-y-5">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
              Ready for Inspection
            </p>
            <h2 className="font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
              Test your own OCT B-scan in 3D right now.
            </h2>
            <p className="text-base leading-relaxed text-slate-300">
              Upload any scan to validate image integrity in memory, inspect its live GPU luminance
              topography mesh, and export a structured research summary PDF.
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
                className="inline-flex h-12 items-center gap-2 rounded-md border border-slate-500/80 bg-[#05080f]/60 px-6 text-sm font-medium text-white backdrop-blur hover:border-white"
              >
                Read Pipeline &amp; API Docs
              </Link>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
