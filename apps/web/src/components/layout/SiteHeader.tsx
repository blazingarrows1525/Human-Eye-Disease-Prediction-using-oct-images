"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowUpRight, Eye } from "lucide-react";
import { fetchApiHealth, type ApiHealth } from "@/lib/api";

const NAV_LINKS = [
  { href: "/studio", label: "Studio" },
  { href: "/atlas", label: "Atlas" },
  { href: "/benchmarks", label: "Benchmarks" },
  { href: "/research", label: "Research" },
];

export function SiteHeader() {
  const pathname = usePathname();
  const [health, setHealth] = useState<ApiHealth | null>(null);
  const [checked, setChecked] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let active = true;
    fetchApiHealth().then((h) => {
      if (active) {
        setHealth(h);
        setChecked(true);
      }
    });
    return () => {
      active = false;
    };
  }, [pathname]);

  const statusText = !checked ? "Checking" : health?.model_loaded ? "Live" : health ? "Online" : "Preview";
  const statusColor = health?.model_loaded ? "bg-teal-400" : health ? "bg-sky-400" : "bg-amber-400";

  return (
    <>
      {/* Floating Fluid-Island Glass Navigation Pill */}
      <header className="pointer-events-none fixed inset-x-0 top-0 z-50 flex justify-center px-4 pt-4 sm:pt-5">
        <div className="pointer-events-auto flex h-13 w-full max-w-5xl items-center justify-between gap-3 rounded-full border border-white/12 bg-[#04070d]/72 pr-1.5 pl-4 shadow-[0_12px_40px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.08)] backdrop-blur-2xl sm:w-auto sm:gap-5">
          <Link
            href="/"
            className="flex shrink-0 items-center gap-2 font-[family-name:var(--font-display)] text-sm font-semibold tracking-tight text-white transition-opacity hover:opacity-90"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-full border border-sky-400/35 bg-sky-400/10 text-sky-300">
              <Eye className="h-3.5 w-3.5" />
            </span>
            <span className="whitespace-nowrap">
              RetinaScope <span className="text-sky-400">AI</span>
            </span>
          </Link>

          <nav className="hidden items-center gap-0.5 md:flex" aria-label="Primary">
            {NAV_LINKS.map((item) => {
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`rounded-full px-3.5 py-1.5 text-[13px] font-medium transition-all duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                    active
                      ? "bg-white/12 text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.14)]"
                      : "text-slate-300 hover:bg-white/[0.06] hover:text-white"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>

          <div className="hidden items-center gap-2.5 md:flex">
            <div
              className="flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-slate-300"
              title={
                health
                  ? `Model Loaded: ${health.model_loaded} · ${health.active_model_id ?? "none"}`
                  : "Backend API offline — using interactive reference preview"
              }
            >
              <span className={`h-1.5 w-1.5 rounded-full ${statusColor}`} />
              <span>{statusText}</span>
            </div>
            <Link
              href="/studio"
              className="group inline-flex h-9 items-center gap-2 rounded-full bg-white py-1 pr-1 pl-3.5 text-xs font-semibold text-[#020408] transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] active:scale-[0.97]"
            >
              <span>Studio</span>
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#020408] text-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5">
                <ArrowUpRight className="h-3.5 w-3.5" />
              </span>
            </Link>
          </div>

          {/* Morphing Mobile Hamburger Button */}
          <button
            type="button"
            className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-white/12 bg-white/[0.04] text-white md:hidden"
            aria-expanded={open}
            aria-label="Toggle navigation menu"
            onClick={() => setOpen((prev) => !prev)}
          >
            <span
              className={`absolute h-px w-4 bg-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                open ? "rotate-45" : "-translate-y-1.5"
              }`}
            />
            <span
              className={`absolute h-px w-4 bg-white transition-opacity duration-300 ${
                open ? "opacity-0" : "opacity-100"
              }`}
            />
            <span
              className={`absolute h-px w-4 bg-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                open ? "-rotate-45" : "translate-y-1.5"
              }`}
            />
          </button>
        </div>
      </header>

      {/* Full-Screen Frosted Glass Mobile Overlay Menu */}
      <div
        className={`fixed inset-0 z-40 flex flex-col justify-center bg-[#020408]/92 px-8 backdrop-blur-3xl transition-all duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] md:hidden ${
          open ? "pointer-events-auto opacity-100" : "pointer-events-none opacity-0"
        }`}
      >
        <nav className="flex flex-col gap-5" aria-label="Mobile Primary">
          {NAV_LINKS.map((item, idx) => (
            <Link
              key={item.href}
              href={item.href}
              onClick={() => setOpen(false)}
              style={{ transitionDelay: open ? `${idx * 65}ms` : "0ms" }}
              className={`font-[family-name:var(--font-display)] text-4xl font-medium tracking-tight text-white transition-all duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                open ? "translate-y-0 opacity-100" : "translate-y-8 opacity-0"
              }`}
            >
              <span className="mr-4 font-mono text-xs text-sky-400">0{idx + 1}</span>
              {item.label}
            </Link>
          ))}
        </nav>
        <Link
          href="/studio"
          onClick={() => setOpen(false)}
          className="mt-10 inline-flex h-13 w-max items-center gap-3 rounded-full bg-white py-1.5 pr-1.5 pl-6 text-sm font-semibold text-[#020408]"
        >
          <span>Launch Diagnostic Studio</span>
          <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[#020408] text-white">
            <ArrowUpRight className="h-4 w-4" />
          </span>
        </Link>
      </div>
    </>
  );
}
