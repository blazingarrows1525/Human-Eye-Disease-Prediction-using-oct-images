"use client";

import { useEffect, useRef, useState } from "react";
import type { DryAnswer } from "@/lib/sight/advice";

const TRIES = 2;
/** Nobody needs to hold out longer than this to show that their eyes are fine, in seconds. */
const LONG_ENOUGH = 30;
const COMPLAINTS = [
  "My eyes burn, sting or feel gritty",
  "My sight blurs, and clears again when I blink",
  "Wind, fans or air conditioning bother my eyes",
  "After reading or screens my eyes feel tired or sore",
];

/** How long somebody can go without blinking, and what else bothers them. */
export function DryTest({ onDone }: { onDone: (answer: DryAnswer) => void }) {
  const [tries, setTries] = useState<number[]>([]);
  const [began, setBegan] = useState<number | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [often, setOften] = useState<Set<number>>(new Set());
  const main = useRef<HTMLButtonElement>(null);
  const running = began !== null;
  useEffect(() => main.current?.focus({ preventScroll: true }), [running, tries.length]);

  useEffect(() => {
    if (began === null) return;
    let frame = requestAnimationFrame(function tick(now) {
      const passed = Math.max(0, now - began) / 1000;
      setSeconds(Math.min(LONG_ENOUGH, passed));
      if (passed >= LONG_ENOUGH) return stop(LONG_ENOUGH);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [began]);

  function stop(after: number) {
    setTries((before) => [...before, after]);
    setBegan(null);
    setSeconds(0);
  }

  if (tries.length === TRIES || tries.includes(LONG_ENOUGH)) {
    return (
      <form
        className="w-full max-w-2xl"
        onSubmit={(event) => {
          event.preventDefault();
          onDone({ seconds: Math.max(...tries), complaints: often.size });
        }}
      >
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">Which of these happen to you often?</h2>
        <div className="mt-7 grid gap-3">
          {COMPLAINTS.map((complaint, i) => (
            <label key={complaint} className="flex cursor-pointer items-center gap-4 bg-white px-5 py-4 text-lg hover:bg-tear has-checked:bg-limbus has-checked:text-white">
              <input
                type="checkbox"
                checked={often.has(i)}
                onChange={() => setOften((before) => new Set(before.has(i) ? [...before].filter((n) => n !== i) : [...before, i]))}
                className="size-5 shrink-0 accent-iris"
              />
              {complaint}
            </label>
          ))}
        </div>
        <button ref={main} type="submit" className="button mt-7 bg-limbus text-white hover:bg-iris">
          {often.size ? "Go on" : "None of these"}
        </button>
      </form>
    );
  }

  // The lid sinks a little while somebody holds out.
  const lid = running ? -60 + 22 * (seconds / LONG_ENOUGH) : 22;
  const upper = `M-92 6C-50 ${lid} 50 ${lid} 92 6`;
  return (
    <div className="grid justify-items-center gap-6 text-center">
      <svg viewBox="-100 -56 200 112" aria-hidden="true" className="w-full max-w-md">
        <clipPath id="lids">
          <path d={`${upper}C50 ${running ? 50 : 26} -50 ${running ? 50 : 26} -92 6Z`} />
        </clipPath>
        <g clipPath="url(#lids)">
          <rect x="-100" y="-56" width="200" height="112" fill="#fff" />
          <image href="/eye/iris-1024.webp" x="-38" y="-40" width="76" height="76" />
        </g>
        <path d={upper} fill="none" stroke="#10252c" strokeWidth="5" strokeLinecap="round" />
      </svg>
      <p className="text-7xl font-bold tracking-tight tabular-nums" aria-live="off">
        {seconds.toFixed(1)}
      </p>
      <p className="max-w-[44ch] text-lg">
        {running
          ? "Look at the screen as usual and don’t blink. Press the moment you have to, or when it stings."
          : tries.length
            ? `That was ${tries[0].toFixed(1)} seconds. Close your eyes for a moment, then try once more.`
            : "Blink twice, press start, and then don’t blink for as long as it’s comfortable."}
      </p>
      <button
        ref={main}
        type="button"
        className="button bg-limbus text-white hover:bg-iris"
        onClick={() => (began === null ? setBegan(performance.now()) : stop((performance.now() - began) / 1000))}
      >
        {running ? "I blinked" : "Start"}
      </button>
    </div>
  );
}
