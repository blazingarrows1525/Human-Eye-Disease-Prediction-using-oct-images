"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { CIRCLE as LOOK, drawCircle } from "@/lib/sight/draw";
import { BENT } from "@/lib/sight/plan";
import { degreesToMm, type Setup } from "@/lib/sight/screen";
import { startSearch, type Threshold } from "@/lib/sight/threshold";
import { Progress } from "./Progress";
import { PAUSE_MS } from "./RingTest";
import { useViewport } from "./useViewport";

/** In degrees of sight: the circle's radius, and the softness of its line. */
const CIRCLE = { radius: 1, thickness: 0.15 };
export const CIRCLE_GRAY = `rgb(${LOOK.gray} ${LOOK.gray} ${LOOK.gray})`;

/** Four circles, and one of them isn't round. */
export function BentTest({ setup, onDone }: { setup: Setup; onDone: (result: Threshold) => void }) {
  const { width, height, dpr } = useViewport();
  const [search] = useState(() => startSearch({ ...BENT, floor: BENT.min }));
  const pick = () => ({ level: search.next(), odd: Math.floor(BENT.choices * Math.random()), turns: Array.from({ length: BENT.choices }, () => 2 * Math.PI * Math.random()) });
  const [trial, setTrial] = useState(pick);
  const [waiting, setWaiting] = useState(false);
  const [progress, setProgress] = useState(0);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  const room = (Math.min(0.94 * width, 0.7 * height, 720) * dpr) / 2;
  const whole = CIRCLE.radius + 4 * CIRCLE.thickness;
  const degree = Math.min(degreesToMm(1, setup.distance) * setup.pixelsPerMm, room / 2 / (whole + 0.12));

  function answer(choice: number) {
    if (waiting) return;
    search.answer(trial.level, choice === trial.odd);
    setProgress(search.progress());
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (search.done()) return onDone(search.result());
      setTrial(pick());
      setWaiting(false);
    }, PAUSE_MS);
  }

  const latest = useRef(answer);
  useEffect(() => {
    latest.current = answer;
  });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const choice = Number(event.key) - 1;
      if (!event.repeat && choice >= 0 && choice < BENT.choices) latest.current(choice);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="grid justify-items-center gap-6">
      <div className="grid grid-cols-2" style={{ width: (2 * room) / dpr, height: (2 * room) / dpr }}>
        {trial.turns.map((turn, i) => (
          <button key={i} type="button" onClick={() => answer(i)} aria-label={`Circle ${i + 1}`} className="relative grid cursor-pointer touch-manipulation place-items-center outline-offset-[-6px] hover:bg-white/8">
            {!waiting && (
              <CirclePicture
                radius={CIRCLE.radius * degree}
                thickness={CIRCLE.thickness * degree}
                bend={i === trial.odd ? (10 ** trial.level / 60) * degree : 0}
                turn={turn}
                dpr={dpr}
              />
            )}
            <span aria-hidden="true" className="absolute bottom-2 left-3 text-base opacity-60">
              {i + 1}
            </span>
          </button>
        ))}
      </div>
      <Progress share={progress}>Which circle isn’t round? Tap it, or press its number. Can’t tell? Guess.</Progress>
    </div>
  );
}

interface CirclePictureProps {
  radius: number;
  thickness: number;
  bend: number;
  turn: number;
  dpr: number;
}

export function CirclePicture({ radius, thickness, bend, turn, dpr }: CirclePictureProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    const { pixels, size } = drawCircle({ radius, thickness, bend, turn, roll: Math.random });
    element.width = element.height = size;
    element.style.width = element.style.height = `${size / dpr}px`;
    pen.putImageData(new ImageData(pixels, size, size), 0, 0);
  }, [radius, thickness, bend, turn, dpr]);
  return <canvas ref={canvas} aria-hidden="true" className="max-w-none" />;
}
