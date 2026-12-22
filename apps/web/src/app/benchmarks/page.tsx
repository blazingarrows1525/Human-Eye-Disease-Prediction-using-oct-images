"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, Cpu } from "lucide-react";
import { AUDIT_BASELINE, HARDWARE_NOTE, MODEL_CATALOG, V2_BENCHMARKS } from "@/lib/content";

export default function BenchmarksPage() {
  const [filter, setFilter] = useState<"all" | "local" | "cloud">("all");

  const filteredModels = MODEL_CATALOG.filter((m) => {
    if (filter === "local") return m.local_rtx3060.toLowerCase().startsWith("yes");
    if (filter === "cloud") return !m.local_rtx3060.toLowerCase().startsWith("yes");
    return true;
  });

  const maxCm = Math.max(...AUDIT_BASELINE.confusion_matrix.flat());

  return (
    <div className="min-h-screen bg-[#05080f] pt-24 pb-20">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="mb-10 max-w-3xl">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-sky-400">
            Forensic Baseline &amp; Model Arena
          </p>
          <h1 className="mt-3 font-[family-name:var(--font-display)] text-3xl font-semibold tracking-tight text-white sm:text-5xl">
            Exact legacy numbers, zero invented benchmarks.
          </h1>
          <p className="mt-3 text-base text-slate-400">
            Every legacy metric below is extracted verbatim from{" "}
            <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-slate-200">
              legacy/Training_model.ipynb
            </code>
            . New Tier 0–3 PyTorch models appear as ready-to-train until patient-disjoint datasets
            are ingested and evaluated.
          </p>
        </div>

        {/* Measured v2.0 Zero-Leakage Leaderboard */}
        <div className="glass-panel mb-10 rounded-2xl border-teal-400/25 p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-[family-name:var(--font-display)] text-xl font-semibold text-white">
                Measured v2.0 Zero-Leakage Leaderboard (RTX 3060 CUDA)
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                {V2_BENCHMARKS.dataset} · {V2_BENCHMARKS.split_audit.train_images} train /{" "}
                {V2_BENCHMARKS.split_audit.val_images} val / {V2_BENCHMARKS.split_audit.test_images}{" "}
                unseen test scans · {V2_BENCHMARKS.split_audit.near_duplicates_removed} near-duplicates removed ·{" "}
                <span className="text-teal-300">0 patient/SHA overlaps</span>
              </p>
            </div>
            <span className="rounded-full bg-teal-400/15 px-3 py-1 font-mono text-[10px] uppercase tracking-wider text-teal-300">
              Verified Real Runs
            </span>
          </div>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[760px] text-left font-mono text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="py-3 pr-4">Model</th>
                  <th className="py-3 pr-4">Test n</th>
                  <th className="py-3 pr-4">Val F1</th>
                  <th className="py-3 pr-4">Test Acc</th>
                  <th className="py-3 pr-4">AUROC</th>
                  <th className="py-3 pr-4">DRUSEN F1 / Recall</th>
                  <th className="py-3 pr-4">Cal. ECE</th>
                  <th className="py-3">Diseased → Normal</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-slate-200">
                {V2_BENCHMARKS.runs.map((r) => (
                  <tr key={r.id} className={r.active_production ? "bg-teal-500/5" : "hover:bg-slate-800/30"}>
                    <td className="py-3 pr-4 font-sans">
                      <span className="font-semibold text-white">{r.label}</span>
                      <span className="block font-mono text-[10px] text-slate-400">{r.family}</span>
                    </td>
                    <td className="py-3 pr-4 tabular-nums">{r.test_samples.toLocaleString()}</td>
                    <td className="py-3 pr-4 tabular-nums">{r.val_macro_f1 !== null ? r.val_macro_f1.toFixed(4) : "—"}</td>
                    <td className="py-3 pr-4 tabular-nums text-teal-300">{(r.test_accuracy * 100).toFixed(2)}%</td>
                    <td className="py-3 pr-4 tabular-nums text-sky-300">{r.auroc_macro_ovr.toFixed(5)}</td>
                    <td className="py-3 pr-4 tabular-nums">
                      {r.drusen_f1.toFixed(4)}
                      {r.drusen_recall !== null && (
                        <span className="ml-1.5 text-amber-300">({(r.drusen_recall * 100).toFixed(1)}%)</span>
                      )}
                    </td>
                    <td className="py-3 pr-4 tabular-nums">{r.ece_calibrated.toFixed(4)}</td>
                    <td className="py-3 tabular-nums">
                      {r.diseased_cleared_as_normal} / {r.total_diseased.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-4 rounded-lg border border-amber-400/20 bg-amber-400/5 px-3.5 py-2.5 text-[11px] leading-relaxed text-amber-200/90">
            <strong>Scientific caveat:</strong> {V2_BENCHMARKS.scientific_caveat}
          </p>
        </div>

        {/* Zero-Shot External Cross-Device Validation (OCTDL2024 + OCTID) */}
        <div className="mb-10 grid gap-6 lg:grid-cols-2">
          {V2_BENCHMARKS.external_cohorts.map((cohort) => (
            <div key={cohort.name} className="glass-panel rounded-2xl p-6">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-white">
                    {cohort.name}
                  </h2>
                  <p className="mt-0.5 font-mono text-[10px] uppercase tracking-wider text-sky-300">
                    {cohort.scanner} · n = {cohort.total_scans}
                  </p>
                </div>
                <span className="rounded-full bg-sky-400/15 px-2.5 py-1 font-mono text-[10px] uppercase text-sky-200">
                  Zero-Shot External
                </span>
              </div>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left font-mono text-[11px]">
                  <thead className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="py-2 pr-3">Class</th>
                      <th className="py-2 pr-3">n</th>
                      <th className="py-2 pr-3">Result</th>
                      <th className="py-2 pr-3">OOD</th>
                      <th className="py-2">Breakdown</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 text-slate-200">
                    {cohort.rows.map((row) => (
                      <tr key={row.label}>
                        <td className="py-2.5 pr-3 font-semibold text-white">{row.label}</td>
                        <td className="py-2.5 pr-3 tabular-nums text-slate-400">{row.n}</td>
                        <td
                          className={`py-2.5 pr-3 tabular-nums ${
                            row.metric_value === "41.2%" ? "text-amber-300" : "text-teal-300"
                          }`}
                        >
                          {row.metric_value}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums text-slate-400">{row.ood_flag_rate}</td>
                        <td className="py-2.5 text-[10px] text-slate-400">{row.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>

        {/* Summary KPI Strip */}
        <div className="mb-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { label: "Legacy Test Accuracy", val: "94.76%", sub: "10,934 unverified split images", color: "text-white" },
            { label: "DRUSEN Test F1", val: "0.788", sub: "21.06% miss rate (187 / 888)", color: "text-amber-300" },
            { label: "False-Normal Clearances", val: "235 / 5,795", sub: "4.06% of diseased scans missed", color: "text-rose-400" },
            { label: "Training Wall Time", val: "4.78 hrs", sub: "Apple M2 Metal · 15 epochs", color: "text-sky-300" },
          ].map((k) => (
            <div key={k.label} className="glass-panel rounded-xl p-5">
              <p className="font-mono text-[11px] uppercase tracking-wider text-slate-500">
                {k.label}
              </p>
              <p className={`mt-2 font-[family-name:var(--font-display)] text-3xl font-semibold tabular-nums ${k.color}`}>
                {k.val}
              </p>
              <p className="mt-1 text-xs text-slate-400">{k.sub}</p>
            </div>
          ))}
        </div>

        {/* Charts Row 1 */}
        <div className="mb-8 grid gap-6 lg:grid-cols-2">
          <div className="glass-panel rounded-2xl p-6">
            <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-white">
              Per-Class Validation F1 (Legacy 15 Epochs)
            </h2>
            <p className="mt-1 text-xs text-amber-300">
              DRUSEN collapsed to 0.00 F1 for epochs 1–3 due to 5.79:1 imbalance and 1000-class head bottleneck.
            </p>
            <div className="mt-5 h-[290px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={AUDIT_BASELINE.epochs}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                  <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1120",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Line type="monotone" dataKey="val_f1_normal" stroke="#14b8a6" name="NORMAL" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_f1_cnv" stroke="#fb7185" name="CNV" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_f1_dme" stroke="#38bdf8" name="DME" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_f1_drusen" stroke="#f59e0b" name="DRUSEN" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-6">
            <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-white">
              Train vs. Validation Loss Divergence
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Validation loss oscillates after epoch 9 while train loss drops to 0.1125 (overfitting).
            </p>
            <div className="mt-5 h-[290px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={AUDIT_BASELINE.epochs}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1120",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Line type="monotone" dataKey="loss" stroke="#38bdf8" name="Train Loss" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_loss" stroke="#fb7185" name="Val Loss" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Confusion Matrix + Class Imbalance */}
        <div className="mb-12 grid gap-6 lg:grid-cols-12">
          <div className="glass-panel rounded-2xl p-6 lg:col-span-7">
            <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-white">
              Legacy Test Confusion Matrix (n = 10,934)
            </h2>
            <p className="mt-1 text-xs text-slate-400">Rows = Actual Class · Columns = Predicted Class</p>
            <div className="mt-5 overflow-x-auto">
              <table className="w-full border-separate border-spacing-1.5 text-center font-mono text-xs">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500">Actual \ Pred</th>
                    {AUDIT_BASELINE.classes.map((c) => (
                      <th key={c} className="p-2 text-slate-300">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {AUDIT_BASELINE.confusion_matrix.map((row, ri) => (
                    <tr key={AUDIT_BASELINE.classes[ri]}>
                      <td className="p-2 text-left font-semibold text-slate-300">
                        {AUDIT_BASELINE.classes[ri]}
                      </td>
                      {row.map((val, ci) => {
                        const diag = ri === ci;
                        const dangerNormal = ci === 3 && ri !== 3 && val > 0;
                        const alpha = Math.max(0.12, val / maxCm);
                        const bg = diag
                          ? `rgba(20, 184, 166, ${Math.min(0.65, alpha + 0.15)})`
                          : dangerNormal
                            ? `rgba(251, 113, 133, ${Math.min(0.6, 0.18 + (val / 150) * 0.42)})`
                            : "rgba(30, 41, 59, 0.65)";
                        return (
                          <td
                            key={ci}
                            className="rounded-lg p-3 tabular-nums text-white"
                            style={{ backgroundColor: bg }}
                          >
                            {val.toLocaleString()}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 flex items-center gap-2 text-xs text-rose-300">
              <AlertTriangle className="h-3.5 w-3.5" />
              Rose cells in the NORMAL column represent 235 diseased scans falsely cleared as normal.
            </p>
          </div>

          <div className="glass-panel rounded-2xl p-6 lg:col-span-5">
            <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold text-white">
              Test Class Imbalance (5.79 : 1)
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Support counts across the legacy test split.
            </p>
            <div className="mt-5 h-[240px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={AUDIT_BASELINE.per_class_test}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="class" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1120",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="support" fill="#38bdf8" radius={[6, 6, 0, 0]} name="Test Samples" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Tier 0-3 Model Catalog */}
        <div className="glass-panel rounded-2xl p-6">
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-xl font-semibold text-white">
                <Cpu className="h-5 w-5 text-sky-400" />
                Tier 0–3 Deep Backbone Catalog (PyTorch + timm + RETFound)
              </h2>
              <p className="mt-1 text-xs text-slate-400">{HARDWARE_NOTE}</p>
            </div>
            <div className="flex gap-2">
              {(["all", "local", "cloud"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`rounded-md border px-3 py-1.5 font-mono text-xs uppercase ${
                    filter === f
                      ? "border-sky-400 bg-sky-400/15 text-sky-200"
                      : "border-slate-700 text-slate-400"
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6 overflow-x-auto">
            <table className="w-full min-w-[780px] text-left text-xs">
              <thead className="border-b border-slate-800 font-mono text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="py-3 pr-4">Tier</th>
                  <th className="py-3 pr-4">Model</th>
                  <th className="py-3 pr-4">Params</th>
                  <th className="py-3 pr-4">Res</th>
                  <th className="py-3 pr-4">Local RTX 3060 (6 GB)</th>
                  <th className="py-3">Role</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-slate-300">
                {filteredModels.map((m) => (
                  <tr key={m.id} className="hover:bg-slate-800/30">
                    <td className="py-3.5 pr-4 font-mono text-[11px] text-sky-300">{m.tier}</td>
                    <td className="py-3.5 pr-4">
                      <p className="font-medium text-white">{m.id}</p>
                      <p className="font-mono text-[10px] text-slate-500">{m.family}</p>
                    </td>
                    <td className="py-3.5 pr-4 font-mono tabular-nums">{m.params_m}M</td>
                    <td className="py-3.5 pr-4 font-mono tabular-nums">{m.resolution}²</td>
                    <td className="py-3.5 pr-4 font-mono text-[11px]">{m.local_rtx3060}</td>
                    <td className="py-3.5 text-slate-400">{m.role}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
