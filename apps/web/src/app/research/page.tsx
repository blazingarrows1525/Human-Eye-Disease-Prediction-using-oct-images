import Link from "next/link";
import { ArrowUpRight, Database, Lock, Server, ShieldAlert } from "lucide-react";
import { API_BASE_URL, GLOBAL_DISCLAIMER } from "@/lib/content";

const DATASETS = [
  {
    name: "Kermany OCT2017",
    citation: "Kermany et al., Cell 172(5), 2018 (Mendeley Data)",
    size: "~84,484 B-scans",
    classes: "4 (CNV, DME, DRUSEN, NORMAL)",
    splitStrategy: "Parse CLASS-PATIENTID-IMG filename → StratifiedGroupKFold (0 leakage).",
  },
  {
    name: "OCTDL",
    citation: "Kulyabin et al., Scientific Data 11:365, 2024",
    size: "2,064 B-scans (821 patients)",
    classes: "7 (AMD, DME, ERM, RAO, RVO, VID, NORMAL)",
    splitStrategy: "Patient-disjoint metadata grouping for external multi-disease validation.",
  },
  {
    name: "OCTID",
    citation: "Gholami et al., Computers & Electrical Engineering, 2020",
    size: "~572 high-res scans",
    classes: "5 (NO, MH, AMD, CSR, DR)",
    splitStrategy: "Cross-device robustness & few-shot transfer testing (RETFound / DINOv2).",
  },
];

export default function ResearchPage() {
  return (
    <div className="min-h-screen bg-[#05080f] pt-24 pb-20">
      <div className="mx-auto max-w-5xl px-5 sm:px-8">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
          Architecture &amp; Governance
        </p>
        <h1 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
          Reproducible ML engineering &amp; honest data provenance.
        </h1>
        <p className="mt-4 text-base leading-relaxed text-slate-400">
          RetinaScope AI replaces a single-file Keras 2.15 prototype with strict separation of
          concerns, verified ONNX artifact integrity, and patient-disjoint training manifests.
        </p>

        {/* Dataset Provenance Correction */}
        <section className="glass-panel mt-10 rounded-2xl p-6 sm:p-8">
          <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
            <Database className="h-5 w-5 text-sky-400" />
            Dataset Provenance &amp; Legacy Citation Correction
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            The legacy README erroneously attributed the training set to the{" "}
            <strong className="text-slate-200">&ldquo;Retinal Image Database (RIDB)&rdquo;</strong>{" "}
            — which in ophthalmic literature is a 100-image <em>fundus biometric identification</em>{" "}
            dataset of healthy eyes, not an OCT pathology dataset. The legacy notebook actually
            consumed 109,310 pre-split images without a patient-ID manifest. Below are the verified
            public OCT benchmarks used in v2.0:
          </p>

          <div className="mt-6 space-y-4">
            {DATASETS.map((d) => (
              <div key={d.name} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-semibold text-white">{d.name}</p>
                  <span className="font-mono text-xs text-sky-300">{d.size}</span>
                </div>
                <p className="mt-1 text-xs text-slate-400">{d.citation}</p>
                <p className="mt-2 font-mono text-[11px] text-slate-300">{d.classes}</p>
                <p className="mt-1 text-xs text-teal-300/90">{d.splitStrategy}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Security & Hardening */}
        <section className="glass-panel mt-6 rounded-2xl p-6 sm:p-8">
          <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
            <Lock className="h-5 w-5 text-teal-400" />
            Security &amp; Clinical Safety Controls
          </h2>
          <ul className="mt-4 grid gap-3 text-sm text-slate-300 sm:grid-cols-2">
            {[
              "Zero disk writes on image upload (in-memory BytesIO decoding).",
              "Magic-byte allowlist (JPEG, PNG, TIFF, BMP) + EXIF stripping.",
              "Decompression-bomb guard (40M pixel ceiling, 15 MB payload cap).",
              "Sliding-window IP rate limiting + strict CSP/X-Frame/nosniff headers.",
              "SHA-256 verification before loading ONNX inference bundles.",
              "Temperature scaling + energy/entropy OOD gating + urgent referral flags.",
              "Zero stack-trace leaks (sanitized 500 JSON responses + request IDs).",
              "No raw model binaries committed to Git; JSON metrics instead of pickle.",
            ].map((item) => (
              <li key={item} className="flex gap-2 rounded-lg border border-slate-800/80 bg-slate-900/40 p-3 text-xs">
                <span className="text-teal-400">✓</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </section>

        {/* API & Deployment */}
        <section className="glass-panel mt-6 rounded-2xl p-6 sm:p-8">
          <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
            <Server className="h-5 w-5 text-sky-400" />
            Inference API &amp; Deployment Topology
          </h2>
          <p className="mt-3 text-sm text-slate-400">
            The Next.js + React Three Fiber web client deploys seamlessly to Vercel or Netlify,
            while the FastAPI + ONNX Runtime inference backend ships as a non-root multi-stage
            Docker container compatible with Hugging Face Spaces, Modal, Railway, Fly.io, or Cloud
            Run.
          </p>
          <div className="mt-5 flex flex-wrap gap-3">
            <a
              href={`${API_BASE_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex h-10 items-center gap-1.5 rounded-md bg-sky-400 px-4 text-xs font-semibold text-slate-950 hover:bg-sky-300"
            >
              Open Swagger / OpenAPI Docs
              <ArrowUpRight className="h-3.5 w-3.5" />
            </a>
            <Link
              href="/studio"
              className="inline-flex h-10 items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-4 text-xs font-medium text-white hover:border-slate-500"
            >
              Launch Diagnostic Studio
            </Link>
          </div>
        </section>

        {/* Regulatory Note */}
        <section className="mt-6 flex items-start gap-3 rounded-2xl border border-rose-500/25 bg-rose-500/5 p-6 text-sm text-rose-200/90">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div>
            <p className="font-semibold text-white">Non-SaMD Research Framing</p>
            <p className="mt-1 text-xs leading-relaxed">{GLOBAL_DISCLAIMER}</p>
          </div>
        </section>
      </div>
    </div>
  );
}
