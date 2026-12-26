"use client";

import { useEffect, useState } from "react";
import type { Results } from "@/lib/sight/advice";
import { forget, history, keep, readDiary, type Entry } from "@/lib/sight/diary";
import type { Power } from "@/lib/sight/focus";
import { snellen } from "@/lib/sight/screen";
import { diopters, isVague } from "./Powers";
import { Part } from "./Report";

/** Today on this person's calendar, like 2026-12-26. */
const today = () => {
  const now = new Date();
  return [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
};

/** From strong minus powers up to none, and a little beyond. */
const POWERS: [number, number] = [-8, 2];
const sure = (power?: Power) => (power && !isVague(power) ? power.glasses : undefined);
const LINES: { name: string; of: (results: Results) => number | undefined; label: (value: number) => string; range: [number, number] }[] = [
  { name: "Power, left eye", of: ({ left }) => sure(left.focus), label: diopters, range: POWERS },
  { name: "Power, right eye", of: ({ right }) => sure(right.focus), label: diopters, range: POWERS },
  { name: "Sharpness, left eye", of: ({ left }) => left.near?.value, label: (v) => snellen(v).feet, range: [1, -0.3] },
  { name: "Sharpness, right eye", of: ({ right }) => right.near?.value, label: (v) => snellen(v).feet, range: [1, -0.3] },
  { name: "Far sight, left eye", of: ({ left }) => left.far?.value, label: (v) => snellen(v).feet, range: [1, -0.3] },
  { name: "Far sight, right eye", of: ({ right }) => right.far?.value, label: (v) => snellen(v).feet, range: [1, -0.3] },
  { name: "Contrast", of: ({ contrast }) => contrast && -contrast.value, label: (v) => v.toFixed(1), range: [0, 2.4] },
  { name: "Side vision, left eye", of: ({ left }) => left.field?.missed.length, label: (v) => `${v} missed`, range: [42, 0] },
  { name: "Side vision, right eye", of: ({ right }) => right.field?.missed.length, label: (v) => `${v} missed`, range: [42, 0] },
];

/** Results over time, kept in this browser if somebody asks for it. */
export function Diary({ results }: { results: Results }) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [state, setState] = useState<"new" | "kept" | "refused">("new");
  useEffect(() => setEntries(readDiary(localStorage)), []);
  useEffect(() => setState("new"), [results]);
  const charts = LINES.map((line) => ({ ...line, points: history(entries, line.of) })).filter(({ points }) => points.length > 1);

  return (
    <Part title="Watch it over time" text="One test on one day says little. A change over weeks says a lot, so test yourself from the same seat about once a month. If a power has moved by a whole diopter, have it measured.">
      <div className="flex flex-wrap items-center gap-4 print:hidden">
        <button
          type="button"
          disabled={state === "kept"}
          className="button bg-limbus text-white hover:bg-iris disabled:bg-iris"
          onClick={() => {
            const worked = keep(localStorage, { day: today(), results });
            setState(worked ? "kept" : "refused");
            setEntries(readDiary(localStorage));
          }}
        >
          {state === "kept" ? "Kept on this device" : "Keep this result on this device"}
        </button>
        {entries.length > 0 && (
          <button
            type="button"
            className="link"
            onClick={() => {
              forget(localStorage);
              setEntries([]);
              setState("new");
            }}
          >
            Delete all {entries.length > 1 && entries.length} kept results
          </button>
        )}
      </div>
      <p className="mt-3 text-base" role="status">
        {state === "refused" ? "Your browser doesn’t let this page store anything. Print the result instead." : "It stays in this browser. We never see it."}
      </p>
      {charts.length > 0 && (
        <div className="mt-10 grid gap-x-10 gap-y-12 sm:grid-cols-2">
          {charts.map(({ name, points, label, range }) => (
            <Trend key={name} name={name} points={points} label={label} range={range} />
          ))}
        </div>
      )}
    </Part>
  );
}

const [WIDE, TALL] = [320, 110];

/** Better is always up. */
function Trend({ name, points, label, range: [worst, best] }: { name: string; points: { day: string; value: number }[]; label: (value: number) => string; range: [number, number] }) {
  const days = points.map(({ day }) => Date.parse(day));
  const span = days[days.length - 1] - days[0] || 1;
  const x = (i: number) => 6 + ((WIDE - 12) * (days[i] - days[0])) / span;
  const y = (value: number) => 8 + (TALL - 16) * Math.min(1, Math.max(0, (best - value) / (best - worst)));
  const last = points[points.length - 1];
  const date = (day: string) => new Date(`${day}T12:00`).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  return (
    <figure>
      <figcaption className="flex items-baseline justify-between gap-4">
        <span>{name}</span>
        <span className="text-2xl font-bold tracking-tight tabular-nums">{label(last.value)}</span>
      </figcaption>
      <svg viewBox={`0 0 ${WIDE} ${TALL}`} role="img" aria-label={points.map(({ day, value }) => `${date(day)}: ${label(value)}`).join(". ")} className="mt-2 w-full bg-white">
        <polyline points={points.map(({ value }, i) => `${x(i)},${y(value)}`).join(" ")} fill="none" stroke="#38625f" strokeWidth="2" strokeLinejoin="round" />
        {points.map(({ day, value }, i) => (
          <circle key={day} cx={x(i)} cy={y(value)} r="4.5" fill="#38625f" stroke="#fff" strokeWidth="2">
            <title>{`${date(day)}: ${label(value)}`}</title>
          </circle>
        ))}
      </svg>
      <p className="mt-1 flex justify-between text-sm">
        <span>{date(points[0].day)}</span>
        <span>{date(last.day)}</span>
      </p>
    </figure>
  );
}
