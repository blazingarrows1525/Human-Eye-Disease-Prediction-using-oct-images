"use client";

import { useEffect, useRef, useState } from "react";
import { TESTS, type TestName } from "../tests";
import { startCase } from "./startCase";

/** The tests as lenses in an optician's case. The same tests are in a list below, for keyboards and screen readers. */
export function LensCase({ onPick }: { onPick: (test: TestName) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<"waiting" | "ready" | "failed">("waiting");
  const [lens, setLens] = useState(0);
  const scene = useRef<ReturnType<typeof startCase>>(null);
  const pick = useRef(onPick);
  useEffect(() => {
    pick.current = onPick;
  });

  useEffect(() => {
    if (!canvas.current) return;
    const started = (scene.current = startCase({
      canvas: canvas.current,
      moves: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      onHover: setLens,
      // A finger covers what it touches, so there the first tap only holds the lens up.
      onPick: (index, touched) => (touched ? setLens(index) : pick.current(TESTS[index].name)),
      onReady: () => setState("ready"),
      onFail: () => setState("failed"),
    }));
    return started.stop;
  }, []);
  useEffect(() => scene.current?.hold(lens), [lens]);

  if (state === "failed") return null;
  const test = TESTS[lens];
  return (
    <div className="grid items-center gap-x-6 px-6 pt-14 sm:px-10 lg:grid-cols-[21rem_1fr] lg:px-14 lg:pt-20">
      <canvas
        ref={canvas}
        aria-hidden="true"
        className={`-mx-4 h-[27rem] w-[calc(100%+2rem)] touch-pan-y transition-opacity duration-700 sm:h-[min(30rem,86svh)] lg:order-2 lg:h-[min(36rem,70svh)] ${state === "ready" ? "" : "opacity-0"}`}
      />
      <div className="min-h-56 lg:order-1">
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{test.title}</h2>
        <p className="mt-4 max-w-[44ch] text-lg">{test.text}</p>
        <button type="button" className="button mt-6 bg-limbus text-white hover:bg-iris" onClick={() => onPick(test.name)}>
          Take this test, {test.minutes} {test.minutes === 1 ? "minute" : "minutes"}
        </button>
      </div>
    </div>
  );
}
