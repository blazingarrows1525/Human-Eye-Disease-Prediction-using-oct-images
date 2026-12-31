"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { inSentence, percent } from "@/lib/content";
import { findingName, MISSED, tally, TESTS } from "@/lib/results";

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
/** The iris, dimmed; its palest thread; and the red of a warning, bright enough for the dark page. */
const FLAGGED = [92, 104, 74];
const UNSURE = [214, 205, 172];
const MISS = [229, 87, 74];
const CHANGE_MS = 700;

type Model = "current" | "previous";
type Test = (typeof TESTS)[number];

/** Dots packed the way cones pack the fovea. Distances are in units where every dot owns the same area. */
const place = (i: number) => [Math.sqrt(i + 0.5) * Math.cos(i * GOLDEN_ANGLE), Math.sqrt(i + 0.5) * Math.sin(i * GOLDEN_ANGLE)] as const;
const scatter = (i: number) => (Math.sin(i * 127.1 + 311.7) * 43758.5453) % 1;

/** 2 for a miss, 1 for "not sure", 0 for a disease named. Misses sit at even steps so they spread over the field. */
function kinds(sick: number, missed: number, unsure: number, offset: number): Uint8Array {
  const kind = new Uint8Array(sick);
  for (let k = 0; k < missed; k++) kind[Math.floor(((k + offset) / missed) * sick)] = 2;
  const rest = Array.from(kind.keys()).filter((i) => kind[i] === 0);
  rest.sort((a, b) => scatter(a) - scatter(b));
  rest.slice(0, unsure).forEach((i) => (kind[i] = 1));
  return kind;
}

export function Misses() {
  const [model, setModel] = useState<Model>("current");
  const cautious = TESTS.map((test) => tally(test.current));

  return (
    <section aria-labelledby="misses-title" className="px-6 py-24 sm:px-10 lg:px-14 lg:py-32">
      <div className="mx-auto max-w-6xl">
        <h2 id="misses-title" className="text-4xl leading-[1.05] font-bold tracking-tight text-balance sm:text-5xl">
          The mistake that matters most
        </h2>
        <p className="mt-4 max-w-[60ch] text-lg">
          …is telling a sick eye it’s fine. Each dot is a scan of a diseased eye that the model had never seen. The red ones
          slipped through as normal. Open one to see it.
        </p>
        <div className="mt-8 flex flex-wrap items-center justify-between gap-x-10 gap-y-5">
          <fieldset className="flex gap-2">
            <legend className="sr-only">Model</legend>
            {(
              [
                ["current", "This model"],
                ["previous", "The one before"],
              ] as const
            ).map(([value, label]) => (
              <label
                key={value}
                className="button cursor-pointer bg-white/12 hover:bg-white/25 has-checked:bg-white has-checked:text-limbus has-focus-visible:outline-3 has-focus-visible:outline-offset-3"
              >
                <input type="radio" name="model" className="sr-only" checked={model === value} onChange={() => setModel(value)} />
                {label}
              </label>
            ))}
          </fieldset>
          <ul className="flex flex-wrap gap-x-6 gap-y-2">
            <Key color={FLAGGED} label="Disease found" />
            <Key color={UNSURE} label="Not sure" />
            <Key color={MISS} label="Called normal" large />
          </ul>
        </div>

        <div className="mt-12 grid items-end gap-x-12 gap-y-14 lg:grid-cols-[auto_1fr_1fr]">
          {TESTS.map((test) => (
            <Field key={test.id} test={test} model={model} />
          ))}
        </div>

        <p className="mt-14 max-w-[64ch] text-lg">
          The price is caution. It also said “not sure” about {percent(cautious[0].healthyUnsure / cautious[0].healthy)} of healthy
          scans on the Heidelberg scanner, {percent(cautious[1].healthyUnsure / cautious[1].healthy)} on the Optovue and{" "}
          {percent(cautious[2].healthyUnsure / cautious[2].healthy)} on the Zeiss.{" "}
          <Link href="/benchmarks" className="link">
            See all the results
          </Link>
        </p>
      </div>
    </section>
  );
}

function Key({ color, label, large = false }: { color: number[]; label: string; large?: boolean }) {
  return (
    <li className="flex items-center gap-2">
      <span aria-hidden="true" className={`rounded-full ${large ? "size-3.5" : "size-2.5"}`} style={{ background: `rgb(${color.join(" ")})` }} />
      {label}
    </li>
  );
}

function Field({ test, model }: { test: Test; model: Model }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const shown = useRef<Model>(model);
  const now = tally(test.current);
  const before = tally(test.previous);
  const told = model === "current" ? now : before;
  const reach = Math.sqrt(now.sick) + 1.6;
  const biggest = Math.sqrt(tally(TESTS[0].current).sick) + 1.6;
  const dots = useMemo(
    () => ({
      current: kinds(now.sick, now.sickMissed, now.sickUnsure, 0.5),
      previous: kinds(before.sick, before.sickMissed, before.sickUnsure, 0.27),
    }),
    [now.sick, now.sickMissed, now.sickUnsure, before.sick, before.sickMissed, before.sickUnsure],
  );
  const misses = MISSED.map((miss, i) => ({ ...miss, id: `missed-${i}` })).filter((miss) => miss.source === test.id);
  const missDots = Array.from(dots.current.keys()).filter((i) => dots.current[i] === 2);

  useEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    const from = dots[shown.current];
    const to = dots[model];
    shown.current = model;
    const still = from === to || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const started = performance.now();
    let frame = 0;

    function draw(time: number) {
      const t = still ? 1 : Math.min(1, (time - started) / CHANGE_MS);
      const size = element!.clientWidth;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      element!.width = element!.height = Math.round(size * ratio);
      const unit = (size * ratio) / (2 * reach);
      const colors = [FLAGGED, UNSURE, MISS];
      pen!.translate(reach * unit, reach * unit);
      // Misses go on top, so draw them last.
      for (const pass of [false, true]) {
        for (let i = 0; i < to.length; i++) {
          const isMiss = to[i] === 2 || from[i] === 2;
          if (isMiss !== pass) continue;
          const a = colors[from[i]];
          const b = colors[to[i]];
          const grow = (from[i] === 2 ? 1 - t : 0) + (to[i] === 2 ? t : 0);
          const [x, y] = place(i);
          pen!.fillStyle = `rgb(${a.map((channel, c) => Math.round(channel + (b[c] - channel) * t)).join(" ")})`;
          pen!.beginPath();
          pen!.arc(x * unit, y * unit, (0.74 + 0.96 * grow) * unit, 0, 2 * Math.PI);
          pen!.fill();
        }
      }
      if (t < 1) frame = requestAnimationFrame(draw);
    }

    draw(started);
    const resized = new ResizeObserver(() => draw(performance.now()));
    resized.observe(element);
    return () => {
      cancelAnimationFrame(frame);
      resized.disconnect();
    };
  }, [model, dots, reach]);

  return (
    <figure>
      <div className="relative max-w-full" style={{ width: `calc(var(--field, min(31rem, 100vw - 3rem)) * ${reach / biggest})` }}>
        <canvas
          ref={canvas}
          role="img"
          aria-label={`${told.sick} dots, one for each scan of a sick eye. ${told.sickMissed} are red.`}
          className="block aspect-square w-full"
        />
        {model === "current" &&
          misses.map((miss, k) => {
            const [x, y] = place(missDots[k]);
            return (
              <button
                key={miss.id}
                type="button"
                popoverTarget={miss.id}
                aria-label={`Missed scan: ${inSentence(findingName(miss.truth))}`}
                className="absolute size-7 -translate-1/2 cursor-pointer rounded-full outline-2 -outline-offset-4 outline-vessel transition-transform hover:scale-125"
                style={{ left: `${50 + (50 * x) / reach}%`, top: `${50 + (50 * y) / reach}%` }}
              />
            );
          })}
      </div>
      {misses.map((miss) => (
        <div
          key={miss.id}
          id={miss.id}
          popover="auto"
          className="m-auto w-[min(60rem,94vw)] bg-pupil p-5 text-white backdrop:bg-limbus/80 sm:p-8"
        >
          {miss.src && <img src={miss.src} alt={`OCT scan labeled ${inSentence(findingName(miss.truth))}`} loading="lazy" className="w-full" />}
          <p className="mt-5 text-2xl font-bold tracking-tight">{findingName(miss.truth)}, missed</p>
          <p className="mt-2 text-lg">
            The model called this eye normal and was {percent(miss.confidence)} sure.
            {!miss.src && " We can’t show the scan, because the license of its collection doesn’t clearly allow it."}
          </p>
          <button type="button" popoverTarget={miss.id} popoverTargetAction="hide" className="button mt-5 bg-white text-limbus hover:bg-tear">
            Close
          </button>
        </div>
      ))}
      <figcaption className="mt-5">
        <p className="text-2xl leading-tight font-bold tracking-tight">
          {told.sickMissed.toLocaleString("en-US")} of {told.sick.toLocaleString("en-US")}
        </p>
        <p className="mt-1">{test.scanner}</p>
        <p className="text-base text-white/75">{test.training}</p>
      </figcaption>
    </figure>
  );
}
