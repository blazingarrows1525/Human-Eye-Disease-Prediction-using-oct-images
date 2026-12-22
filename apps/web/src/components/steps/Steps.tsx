"use client";

import { useEffect, useRef, useState } from "react";
import data from "@/data/scans.json";
import { CLASS_NAMES, percent } from "@/lib/content";
import { MIN_CONFIDENCE } from "@/lib/results";

const { steps } = data;
const [uploadWidth, uploadHeight] = steps.upload;
const [inputWidth, inputHeight] = steps.size;
const [left, top, right, bottom] = steps.box;
const STAGE = uploadWidth / uploadHeight;

/** The camera move from the whole upload to the part the model reads, which lands where the model's input has it. */
const fit = Math.min(inputWidth / ((right - left) * uploadWidth), inputHeight / ((bottom - top) * uploadHeight));
const zoom = (fit * uploadWidth) / inputWidth;
const WHOLE = { transform: "none", clipPath: "inset(0)" };
const CLOSE_UP = {
  transform: `translate(${50 - 50 * zoom * (left + right)}%, ${50 - 50 * zoom * (top + bottom)}%) scale(${zoom})`,
  clipPath: `inset(${100 * top}% ${100 * (1 - right)}% ${100 * (1 - bottom)}% ${100 * left}%)`,
};

/** One real scan on its way from upload to answer. The picture stays put while the words scroll past. */
export function Steps({ steps: words }: { steps: { title: string; text: string }[] }) {
  const [active, setActive] = useState(0);
  const items = useRef<(HTMLLIElement | null)[]>([]);

  useEffect(() => {
    const watcher = new IntersectionObserver(
      (entries) => {
        const entry = entries.find(({ isIntersecting }) => isIntersecting);
        if (entry) setActive(items.current.indexOf(entry.target as HTMLLIElement));
      },
      { rootMargin: "-58% 0px -40% 0px" },
    );
    items.current.forEach((item) => item && watcher.observe(item));
    return () => watcher.disconnect();
  }, []);

  return (
    <div className="bg-pupil text-white beside:grid beside:grid-cols-[1.7fr_1fr]">
      <div
        className="sticky top-0 z-[1] flex h-[44svh] items-center overflow-hidden bg-pupil px-6 [--room:41svh] sm:px-10 lg:px-14 beside:h-svh beside:[--room:88svh]"
        aria-hidden="true"
      >
        <Picture active={active} />
      </div>
      <ol className="px-6 pb-[20svh] sm:px-10 lg:pr-14 beside:py-[12svh] beside:pl-0">
        {words.map((step, i) => (
          <li
            key={step.title}
            ref={(element) => {
              items.current[i] = element;
            }}
            className={`flex min-h-[56svh] flex-col justify-center transition-opacity duration-500 beside:min-h-[78svh] ${active === i ? "" : "opacity-60"}`}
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

function Picture({ active }: { active: number }) {
  const [found, resized, twice, scored, limit, shown] = [0, 1, 2, 3, 4, 5].map((step) => step === active);
  const fade = (on: boolean) => `transition-opacity duration-500 ${on ? "" : "opacity-0"}`;
  return (
    <div className="relative mx-auto" style={{ aspectRatio: STAGE, width: `min(100%, calc(var(--room) * ${STAGE}))`, perspective: "80rem" }}>
      <img
        src={steps.whole}
        alt=""
        className={`absolute inset-0 h-full w-full origin-top-left transition-[transform,clip-path,opacity] duration-1000 ease-[cubic-bezier(0.6,0,0.2,1)] ${found || resized || shown ? "" : "opacity-0"}`}
        style={found || shown ? WHOLE : CLOSE_UP}
      />
      <img src={steps.heat} alt="" className={`absolute inset-0 h-full w-full ${fade(shown)} ${shown ? "delay-800" : ""}`} />
      <div className={`absolute inset-0 overflow-hidden ${fade(found)}`}>
        <span
          className="absolute shadow-[0_0_0_2px_#fff,0_0_0_100vmax_rgb(0_0_0/0.62)]"
          style={{ left: `${100 * left}%`, top: `${100 * top}%`, width: `${100 * (right - left)}%`, height: `${100 * (bottom - top)}%` }}
        />
      </div>

      {[false, true].map((mirrored) => (
        <div
          key={String(mirrored)}
          className={`absolute inset-x-0 top-1/2 transition-[transform,opacity] duration-1000 ease-[cubic-bezier(0.6,0,0.2,1)] ${
            twice || (resized && !mirrored) ? "" : "opacity-0"
          } ${resized ? "delay-700" : ""}`}
          style={{
            transform:
              active < 2
                ? "translateY(-50%) scale(1) rotateY(0deg)"
                : `translateY(${mirrored ? -11 : -89}%) scale(0.72) rotateY(${mirrored ? 180 : 0}deg)`,
          }}
        >
          <img src={steps.input} alt="" className="w-full outline-1 outline-white/60" />
          <p className={`absolute inset-x-0 top-full mt-3 text-center text-white/75 tabular-nums ${fade(resized)}`}>
            {inputWidth} × {inputHeight} pixels
          </p>
        </div>
      ))}

      <div className={`absolute inset-0 grid content-center ${fade(scored || limit)}`}>
        <dl className="relative grid gap-3 lg:gap-8">
          {Object.entries(steps.probabilities)
            .sort((a, b) => b[1] - a[1])
            .map(([code, share]) => (
              <div key={code} className="grid grid-cols-[1fr_auto] items-baseline gap-x-4">
                <dt className="lg:text-2xl">{CLASS_NAMES[code]}</dt>
                <dd className="relative z-[1] bg-pupil pl-1 font-bold tabular-nums lg:text-2xl">{share < 0.01 ? "under 1%" : percent(share)}</dd>
                <div className="col-span-2 mt-1 h-2.5 bg-white/15 lg:mt-2 lg:h-5">
                  <div
                    className="h-full origin-left bg-white transition-transform duration-700"
                    style={{ width: `${100 * share}%`, transform: `scaleX(${active >= 3 ? 1 : 0})` }}
                  />
                </div>
              </div>
            ))}
          <div className={`absolute -inset-y-3 border-l-2 border-dashed border-[#ffaa00] ${fade(limit)}`} style={{ left: `${100 * MIN_CONFIDENCE}%` }}>
            <span className="absolute -top-1 right-full mr-2 bg-pupil px-1 whitespace-nowrap text-[#ffaa00] lg:text-xl">
              {percent(MIN_CONFIDENCE)}
            </span>
          </div>
        </dl>
      </div>
    </div>
  );
}
