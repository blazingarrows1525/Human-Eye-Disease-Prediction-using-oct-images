"use client";

import { useEffect, useRef, useState } from "react";
import { toLight } from "@/lib/sight/light";
import type { Look } from "@/lib/sight/focus";
import { FADING, PINHOLE, SHARPNESS } from "@/lib/sight/plan";
import { degreesToMm, finestLogMar, gapMm, type Setup } from "@/lib/sight/screen";
import { startSearch, type Threshold } from "@/lib/sight/threshold";
import { Dial, DIAL_ROOM } from "./Dial";
import { Progress } from "./Progress";
import { RingPicture } from "./RingPicture";
import { useViewport } from "./useViewport";

/** The gray behind fading rings is a whole step of the screen, so only the ring itself is made of mixed shades. */
export const GRAY = { code: 188, light: toLight(188) };
/** The letters on the contrast chart doctors use fill 2.8 degrees, and a ring is five gaps wide. */
const FADING_GAP = 2.8 / 5;
export const PAUSE_MS = 320;

export const dialSize = ({ width, height }: { width: number; height: number }) => Math.min(0.94 * width, 0.66 * height, 640);
export const PAPER_TONE = { rest: "#dbe4e7", chosen: "#38625f" };
const anyDirection = () => Math.floor(8 * Math.random());

/** The gap to draw for this size, in device pixels, and the size it really is once it fits the screen. */
export function fitGap(level: number, distance: number, pixelsPerMm: number, largest: number) {
  const wanted = gapMm(level, distance) * pixelsPerMm;
  const gap = Math.min(largest, Math.max(1, wanted));
  return { gap, level: level + Math.log10(gap / wanted) };
}

interface RingTestProps {
  kind: "sharpness" | "pinhole" | "contrast";
  setup: Setup;
  /** How far away the eyes are right now, if the camera knows. */
  distanceNow: () => number | null;
  onDone: (result: Threshold, looks: Look[]) => void;
}

/** Rings that shrink, or rings that fade. Either way the question is where the gap is. */
export function RingTest({ kind, setup, distanceNow, onDone }: RingTestProps) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const largestGap = (DIAL_ROOM * size * viewport.dpr) / 5.4;
  const shrinking = kind !== "contrast";

  const [search] = useState(() => {
    if (!shrinking) return startSearch({ ...FADING, floor: FADING.min });
    const plan = kind === "pinhole" ? PINHOLE : SHARPNESS;
    const floor = finestLogMar(setup.distance, setup.pixelsPerMm);
    return startSearch({ ...plan, max: Math.min(plan.max, floor + Math.log10(largestGap)), floor });
  });

  function pick() {
    const direction = anyDirection();
    const level = search.next();
    // Whoever leans in gets smaller rings, so that leaning in doesn't help.
    const distance = distanceNow() ?? setup.distance;
    if (!shrinking) return { direction, distance, level, gap: Math.min(degreesToMm(FADING_GAP, distance) * setup.pixelsPerMm, largestGap) };
    return { direction, distance, ...fitGap(level, distance, setup.pixelsPerMm, largestGap) };
  }
  const [trial, setTrial] = useState(pick);
  const [progress, setProgress] = useState(0);
  const looks = useRef<Look[]>([]);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  const [paused, setPaused] = useState(false);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (paused) return;
    const right = direction === trial.direction;
    search.answer(trial.level, right);
    looks.current.push({ distance: trial.distance, level: trial.level, choices: 8, right });
    setProgress(search.progress());
    setPaused(true);
    pause.current = setTimeout(() => {
      if (search.done()) return onDone(search.result(), looks.current);
      setTrial(pick());
      setPaused(false);
    }, PAUSE_MS);
  }

  const background = shrinking ? 1 : GRAY.light;
  return (
    <div className="grid justify-items-center gap-6">
      <Dial size={size} choices={8} tone={shrinking ? PAPER_TONE : { rest: "#a3a9ab", chosen: "#38625f" }} onAnswer={answer}>
        {!paused && (
          <RingPicture
            gap={trial.gap}
            direction={trial.direction}
            background={background}
            ink={shrinking ? 0 : background * (1 - 10 ** trial.level)}
            dpr={viewport.dpr}
          />
        )}
      </Dial>
      <Progress share={progress}>Where is the gap? Can’t tell? Guess.</Progress>
    </div>
  );
}
