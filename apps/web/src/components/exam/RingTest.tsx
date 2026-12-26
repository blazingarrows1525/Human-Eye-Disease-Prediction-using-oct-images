"use client";

import { useEffect, useRef, useState } from "react";
import { FADING, SHARPNESS } from "@/lib/sight/plan";
import { toLight } from "@/lib/sight/light";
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
const PAUSE_MS = 320;

export const dialSize = ({ width, height }: { width: number; height: number }) => Math.min(0.94 * width, 0.66 * height, 640);
const anyDirection = () => Math.floor(8 * Math.random());

interface RingTestProps {
  kind: "sharpness" | "contrast";
  setup: Setup;
  onDone: (result: Threshold) => void;
}

/** Rings that shrink, or rings that fade. Either way the question is where the gap is. */
export function RingTest({ kind, setup, onDone }: RingTestProps) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const largestGap = (DIAL_ROOM * size * viewport.dpr) / 5.4;

  const [search] = useState(() => {
    if (kind === "contrast") return startSearch({ ...FADING, floor: FADING.min });
    const floor = finestLogMar(setup.distance, setup.pixelsPerMm);
    return startSearch({ ...SHARPNESS, max: Math.min(SHARPNESS.max, floor + Math.log10(largestGap)), floor });
  });
  const [trial, setTrial] = useState(() => ({ level: search.next(), direction: anyDirection() }));
  const [progress, setProgress] = useState(0);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  const [paused, setPaused] = useState(false);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (paused) return;
    search.answer(trial.level, direction === trial.direction);
    setProgress(search.progress());
    setPaused(true);
    pause.current = setTimeout(() => {
      if (search.done()) return onDone(search.result());
      setTrial({ level: search.next(), direction: anyDirection() });
      setPaused(false);
    }, PAUSE_MS);
  }

  const shrinking = kind === "sharpness";
  const background = shrinking ? 1 : GRAY.light;
  const mm = shrinking ? gapMm(trial.level, setup.distance) : degreesToMm(FADING_GAP, setup.distance);

  return (
    <div className="grid justify-items-center gap-6">
      <Dial
        size={size}
        choices={8}
        tone={shrinking ? { rest: "#dbe4e7", chosen: "#38625f" } : { rest: "#a3a9ab", chosen: "#38625f" }}
        onAnswer={answer}
      >
        {!paused && (
          <RingPicture
            gap={Math.min(mm * setup.pixelsPerMm, largestGap)}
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
