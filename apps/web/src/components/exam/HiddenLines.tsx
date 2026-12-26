"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { BARS, drawBars } from "@/lib/sight/draw";
import type { Focus } from "@/lib/sight/focus";
import { PLACES, startCylinder } from "@/lib/sight/lines";
import { finestLogMar, type Setup } from "@/lib/sight/screen";
import { FourPlaces } from "./FourPlaces";
import { PaperStep, reminder, startDrift, usePaper } from "./PaperStep";
import { Progress } from "./Progress";
import { fitGap, PAUSE_MS } from "./RingTest";
import type { Eye } from "./tests";
import { useViewport } from "./useViewport";

/** Questions from one distance before the paper is used again. */
const BLOCK = 7;
export const LINES_GRAY = `rgb(${BARS.gray} ${BARS.gray} ${BARS.gray})`;

interface HiddenLinesProps {
  eye: Eye;
  setup: Setup;
  known: Focus;
  lens: number;
  /** The direction that stays sharp, in degrees. */
  direction: number;
  distanceNow: () => number | null;
  onDone: (found: ReturnType<ReturnType<typeof startCylinder>["result"]>) => void;
}

/** Thin lines in one of four places. They run along the sharp direction or across it, and vanish where the eye is out of focus. */
export function HiddenLines({ eye, setup, known, lens, direction, distanceNow, onDone }: HiddenLinesProps) {
  const { width, height, dpr } = useViewport();
  const size = Math.min(0.94 * width, 0.7 * height, 720);
  const ruler = usePaper();
  const [search] = useState(() => startCylinder(known, lens));
  const finest = (distance: number) => finestLogMar(distance, setup.pixelsPerMm);
  const best = () => ruler.distances.indexOf(search.next(ruler.distances, finest).distance);
  const [place, setPlace] = useState(best);
  const distance = ruler.distances[place];
  const [placed, setPlaced] = useState(false);
  const [drift] = useState(() => startDrift(distanceNow));
  const asked = useRef(0);
  const [progress, setProgress] = useState(0);
  const [waiting, setWaiting] = useState(false);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function pick() {
    const at = drift.correct(distance);
    const { crossed, level } = search.next([at], finest);
    const largest = (0.42 * size * dpr) / BARS.length;
    return { distance: at, crossed, where: Math.floor(PLACES * Math.random()), ...fitGap(level, at, setup.pixelsPerMm, largest) };
  }
  const [trial, setTrial] = useState(pick);

  function answer(where: number) {
    if (waiting) return;
    search.answer({ distance: trial.distance, lens, crossed: trial.crossed, level: trial.level, right: where === trial.where });
    asked.current++;
    setProgress(search.progress());
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (search.done()) return onDone(search.result());
      setWaiting(false);
      if (asked.current % BLOCK === 0) {
        const next = best();
        if (next !== place) {
          setPlace(next);
          return setPlaced(false);
        }
      }
      setTrial(pick());
    }, PAUSE_MS);
  }

  if (!placed) {
    return (
      <PaperStep
        ruler={ruler}
        place={place}
        first={!asked.current}
        eye={eye}
        onReady={() => {
          drift.hold();
          setTrial(pick());
          setPlaced(true);
        }}
      />
    );
  }

  return (
    // The gray reaches the edges of the window, so that nothing but the lines stands out.
    <div className="absolute inset-0 grid place-content-center justify-items-center gap-6 pb-6" style={{ background: LINES_GRAY }}>
      <FourPlaces size={size} name="Place" onAnswer={answer}>
        {(i) => !waiting && i === trial.where && <BarsPicture width={trial.gap} angle={direction + (trial.crossed ? 90 : 0)} dpr={dpr} />}
      </FourPlaces>
      <Progress share={progress}>In which place are lines? Tap it, or press its number. Can’t tell? Guess. {reminder(eye, distance)}</Progress>
    </div>
  );
}

export function BarsPicture({ width, angle, dpr }: { width: number; angle: number; dpr: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    const { pixels, size } = drawBars({ width, angle, roll: Math.random });
    element.width = element.height = size;
    element.style.width = element.style.height = `${size / dpr}px`;
    pen.putImageData(new ImageData(pixels, size, size), 0, 0);
    // Even half a pixel off, the browser would blur the lines itself.
    element.style.translate = "none";
    const { left, top } = element.getBoundingClientRect();
    const nudge = (n: number) => (Math.round(n * dpr) - n * dpr) / dpr;
    element.style.translate = `${nudge(left)}px ${nudge(top)}px`;
  }, [width, angle, dpr]);
  return <canvas ref={canvas} aria-hidden="true" className="max-w-none" />;
}
