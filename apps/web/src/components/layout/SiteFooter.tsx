import Link from "next/link";
import { ShieldAlert } from "lucide-react";
import { GLOBAL_DISCLAIMER } from "@/lib/content";

export function SiteFooter() {
  return (
    <footer className="border-t border-white/10 bg-[#020408]">
      <div className="mx-auto max-w-7xl px-5 py-12 sm:px-8">
        <div className="mb-8 flex items-start gap-3 rounded-lg border border-rose-500/20 bg-rose-500/5 p-4 text-xs leading-relaxed text-rose-200/90">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <p>{GLOBAL_DISCLAIMER}</p>
        </div>

        <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="font-[family-name:var(--font-display)] text-base font-semibold text-white">
              RetinaScope <span className="text-sky-400">AI</span>
            </p>
            <p className="mt-2 text-sm text-slate-400">
              Open-source retinal OCT research platform built with PyTorch, FastAPI, ONNX Runtime,
              and React Three Fiber.
            </p>
          </div>

          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-slate-500">Platform</p>
            <ul className="mt-3 space-y-2 text-sm text-slate-300">
              <li>
                <Link href="/studio" className="hover:text-sky-300">
                  Diagnostic Studio
                </Link>
              </li>
              <li>
                <Link href="/atlas" className="hover:text-sky-300">
                  3D Disease Atlas
                </Link>
              </li>
              <li>
                <Link href="/benchmarks" className="hover:text-sky-300">
                  Audit &amp; Benchmarks
                </Link>
              </li>
              <li>
                <Link href="/research" className="hover:text-sky-300">
                  Architecture &amp; Docs
                </Link>
              </li>
            </ul>
          </div>

          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-slate-500">ML Stack</p>
            <ul className="mt-3 space-y-2 text-sm text-slate-400">
              <li>PyTorch · timm · RETFound</li>
              <li>Patient-Disjoint Group Splits</li>
              <li>ONNX Runtime + SHA-256 Registry</li>
              <li>Grad-CAM++ · Energy OOD Gate</li>
            </ul>
          </div>

          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-slate-500">Provenance</p>
            <ul className="mt-3 space-y-2 text-sm text-slate-400">
              <li>Kermany et al. (Cell, 2018)</li>
              <li>Kulyabin et al. OCTDL (2024)</li>
              <li>Gholami et al. OCTID (2020)</li>
              <li>MIT Licensed · v2.0.0</li>
            </ul>
          </div>
        </div>

        <div className="mt-10 flex flex-col justify-between gap-3 border-t border-slate-800/80 pt-6 text-xs text-slate-500 sm:flex-row">
          <p>© {new Date().getFullYear()} RetinaScope AI Research Platform. MIT License.</p>
          <p>
            Editorial eye, portrait, clinic &amp; reference OCT visuals are illustrative AI-generated
            simulations for education — not real patient photographs or clinical radiographs.
          </p>
        </div>
      </div>
    </footer>
  );
}
