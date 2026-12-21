"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, Eye, Menu, X } from "lucide-react";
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

  const statusText = !checked
    ? "API Check"
    : health?.model_loaded
      ? "Model Live"
      : health
        ? "API Online"
        : "Preview Mode";

  const statusColor = health?.model_loaded
    ? "bg-teal-400"
    : health
      ? "bg-sky-400"
      : "bg-amber-400";

  return (
    <header className="fixed inset-x-0 top-0 z-50 border-b border-slate-400/10 bg-[#05080f]/80 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5 sm:px-8">
        <Link
          href="/"
          className="flex items-center gap-2.5 font-[family-name:var(--font-display)] text-lg font-semibold tracking-tight text-white transition-opacity hover:opacity-90"
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-400/10 text-sky-300">
            <Eye className="h-4 w-4" />
          </span>
          <span>
            RetinaScope <span className="text-sky-400">AI</span>
          </span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex" aria-label="Primary">
          {NAV_LINKS.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-md px-3.5 py-2 text-sm font-medium transition-colors ${
                  active
                    ? "bg-slate-800/80 text-white"
                    : "text-slate-300 hover:bg-slate-800/40 hover:text-white"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="hidden items-center gap-3 md:flex">
          <div
            className="flex items-center gap-2 rounded-full border border-slate-700/80 bg-slate-900/70 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-slate-300"
            title={
              health
                ? `CUDA: ${health.cuda_available ? health.gpu_name ?? "Yes" : "CPU"} · Model Loaded: ${health.model_loaded}`
                : "Backend API offline — using interactive reference preview"
            }
          >
            <span className={`h-2 w-2 rounded-full ${statusColor}`} />
            <Activity className="h-3 w-3 text-slate-400" />
            <span>{statusText}</span>
          </div>
          <Link
            href="/studio"
            className="inline-flex h-9 items-center rounded-md bg-sky-400 px-4 text-sm font-semibold text-slate-950 transition-transform hover:bg-sky-300 active:scale-[0.98]"
          >
            Open Studio
          </Link>
        </div>

        <button
          type="button"
          className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-slate-700 text-slate-200 md:hidden"
          aria-expanded={open}
          aria-label="Toggle navigation menu"
          onClick={() => setOpen((prev) => !prev)}
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {open && (
        <div className="border-t border-slate-800 bg-[#05080f] px-5 py-4 md:hidden">
          <div className="flex flex-col gap-2">
            {NAV_LINKS.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setOpen(false)}
                className="flex h-11 items-center rounded-md px-3 text-base font-medium text-slate-200 hover:bg-slate-800/60"
              >
                {item.label}
              </Link>
            ))}
            <Link
              href="/studio"
              onClick={() => setOpen(false)}
              className="mt-2 flex h-11 items-center justify-center rounded-md bg-sky-400 text-sm font-semibold text-slate-950"
            >
              Open Studio
            </Link>
          </div>
        </div>
      )}
    </header>
  );
}
