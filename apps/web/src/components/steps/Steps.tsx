"use client";

import { useEffect, useRef, useState } from "react";
import data from "@/data/scans.json";
import { CLASS_NAMES, percent } from "@/lib/content";
import { MIN_CONFIDENCE } from "@/lib/results";
import { Picture } from "./Picture";
import { startLine } from "./startLine";

const { size, stages, probabilities } = data.steps;
/** The same as the variant "beside" in the stylesheet. */
const WIDE = "(min-width: 64rem), (min-width: 40rem) and (max-height: 640px)";
/** The share of the width that the words leave free when they stand beside the picture. */
const BESIDE = 0.63;

/** One real scan on its way from upload to answer. The picture stays put while the words scroll past. */
export function Steps({ steps: words }: { steps: { title: string; text: string }[] }) {
  const [active, setActive] = useState(0);
  const [state, setState] = useState<"waiting" | "ready" | "failed">("waiting");
  const items = useRef<(HTMLLIElement | null)[]>([]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const wide = window.matchMedia(WIDE);

    /** 0 at the first step, 1 at the second. Most of a step's scrolling is for reading it, the rest is for the way. */
    function whereabouts(): number {
      // Halfway down the part of the screen that has no picture over it.
      const line = (wide.matches ? 0.5 : 0.72) * window.innerHeight;
      const middles = items.current.map((item) => {
        const box = item?.getBoundingClientRect();
        return box ? box.top + box.height / 2 : 0;
      });
      const next = middles.findIndex((middle) => middle > line);
      if (next === 0) return 0;
      if (next === -1) return middles.length - 1;
      const way = (line - middles[next - 1]) / (middles[next] - middles[next - 1]);
      return next - 1 + Math.min(1, Math.max(0, (way - 0.2) / 0.6));
    }

    const onScroll = () => setActive(Math.round(whereabouts()));
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);

    const stop =
      canvas.current && labels.current
        ? startLine({
            canvas: canvas.current,
            whereabouts,
            clear: () => (wide.matches ? BESIDE : 1),
            words: labels.current,
            moves: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
            onReady: () => setState("ready"),
            onFail: () => setState("failed"),
          })
        : () => {};
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      stop();
    };
  }, []);

  return (
    <div className="relative bg-pupil text-white">
      <div className="sticky top-0 z-[1] h-[44svh] overflow-hidden bg-pupil beside:z-0 beside:h-svh" aria-hidden="true">
        {state !== "ready" && (
          <div className="flex h-full items-center px-6 [--room:41svh] sm:px-10 lg:px-14 beside:w-[63%] beside:[--room:88svh]">
            <Picture active={active} />
          </div>
        )}
        {state !== "failed" && (
          <>
            <canvas ref={canvas} className={`absolute inset-0 h-full w-full transition-opacity duration-700 ${state === "ready" ? "" : "opacity-0"}`} />
            <div className="absolute inset-0 hidden bg-linear-to-r from-transparent from-54% to-black to-64% beside:block" />
            <div ref={labels} className={`text-sm leading-tight whitespace-nowrap tabular-nums sm:text-base lg:text-lg ${state === "ready" ? "" : "invisible"}`}>
              <Label place="size">
                {size[0]} × {size[1]} pixels
              </Label>
              <Label place="plain">As it is</Label>
              <Label place="mirrored">Mirrored</Label>
              {stages.map(({ maps, width, height }, i) => (
                <Label key={maps} place={`stage-${i}`}>
                  {maps} maps
                  <br />
                  {width} × {height}
                </Label>
              ))}
              {Object.entries(probabilities).map(([code, value]) => (
                <Label key={code} place={code}>
                  <span className="mx-auto block w-min whitespace-normal lg:w-auto lg:whitespace-nowrap">{CLASS_NAMES[code]}</span>
                  <b>{value < 0.01 ? "<1%" : percent(value)}</b>
                </Label>
              ))}
              <Label place="limit">
                <b className="text-[#ffaa00]">{percent(MIN_CONFIDENCE)}</b>
              </Label>
            </div>
          </>
        )}
      </div>
      <ol className="relative px-6 pb-[20svh] sm:px-10 lg:pr-14 beside:-mt-[100svh] beside:ml-[63%] beside:py-[12svh] beside:pl-0">
        {words.map((step, i) => (
          <li
            key={step.title}
            ref={(element) => {
              items.current[i] = element;
            }}
            className={`flex min-h-[56svh] flex-col justify-center transition-opacity duration-500 beside:min-h-[92svh] ${active === i ? "" : "opacity-60"}`}
          >
            <h2 className="text-3xl leading-tight font-bold tracking-tight">
              {i + 1}. {step.title}
            </h2>
            <p className="mt-4 max-w-[46ch] text-lg leading-relaxed text-white/90">{step.text}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

function Label({ place, children }: { place: string; children: React.ReactNode }) {
  return (
    <p data-place={place} className="absolute top-0 left-0 text-center opacity-0 [text-shadow:0_0_6px_#000,0_0_2px_#000]">
      {children}
    </p>
  );
}
