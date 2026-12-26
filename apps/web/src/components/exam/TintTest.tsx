"use client";

import { useEffect, useRef, useState } from "react";
import { startFocus, type Answer, type Tint } from "@/lib/sight/focus";
import { finestLogMar, type Setup } from "@/lib/sight/screen";
import { PaperStep, reminder, startDrift, usePaper } from "./PaperStep";
import { Progress } from "./Progress";
import { RingPicture } from "./RingPicture";
import { fitGap, PAUSE_MS } from "./RingTest";
import type { Eye } from "./tests";
import { useViewport } from "./useViewport";

const ROUNDS = 12;
/** Questions from one distance before the paper is used again. */
const BLOCK = 3;
/** Equally bright on a screen, so that only sharpness can tell them apart. */
export const TINTS = { red: "rgb(255 0 0)", green: "rgb(0 148 0)" };
/** Rings a little larger than the smallest readable ones show blur best. */
const [LARGER, LARGEST] = [0.08, 0.8];
const SPOTS = [[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]];

interface TintTestProps {
  eye: Eye;
  setup: Setup;
  before: Answer[];
  lens?: number;
  distanceNow: () => number | null;
  onDone: (tints: Tint[]) => void;
}

/** The same black rings on red and on green. Whichever looks sharper tells on which side of the far point the screen is. */
export function TintTest({ eye, setup, before, lens = 0, distanceNow, onDone }: TintTestProps) {
  const { width, height, dpr } = useViewport();
  const side = Math.min(0.45 * width, 0.56 * height, 360);
  const ruler = usePaper();
  const [focus] = useState(() => startFocus(before, { rounds: ROUNDS }));
  const best = () => ruler.distances.indexOf(focus.nextTint(ruler.distances, lens));
  const [place, setPlace] = useState(best);
  const distance = ruler.distances[place];
  const [placed, setPlaced] = useState(false);
  const [drift] = useState(() => startDrift(distanceNow));
  const tints = useRef<Tint[]>([]);
  const [progress, setProgress] = useState(0);
  const [waiting, setWaiting] = useState(false);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function draw() {
    const at = drift.correct(distance);
    const level = Math.min(LARGEST, Math.max(focus.limit({ distance: at, lens }) + LARGER, finestLogMar(at, setup.pixelsPerMm) + 0.2));
    return {
      distance: at,
      redLeft: Math.random() < 0.5,
      gap: fitGap(level, at, setup.pixelsPerMm, (side * dpr) / 20).gap,
      directions: SPOTS.map(() => Math.floor(8 * Math.random())),
    };
  }
  const [trial, setTrial] = useState(draw);

  function answer(red: boolean) {
    if (waiting || !placed) return;
    const tint: Tint = { distance: trial.distance, red, ...(lens && { lens }) };
    focus.answer(tint);
    tints.current.push(tint);
    setProgress(focus.progress());
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (focus.done()) return onDone(tints.current);
      setWaiting(false);
      if (tints.current.length % BLOCK === 0) {
        const next = best();
        if (next !== place) {
          setPlace(next);
          return setPlaced(false);
        }
      }
      setTrial(draw());
    }, PAUSE_MS);
  }

  const latest = useRef(answer);
  useEffect(() => {
    latest.current = answer;
  });
  useEffect(() => {
    const onKey = ({ key, repeat }: KeyboardEvent) => {
      if (repeat || !["ArrowLeft", "ArrowRight", "ArrowDown"].includes(key)) return;
      latest.current(key !== "ArrowDown" && (key === "ArrowLeft") === trial.redLeft);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [trial.redLeft]);

  if (!placed) {
    return (
      <PaperStep
        ruler={ruler}
        place={place}
        first={!tints.current.length}
        eye={eye}
        onReady={() => {
          drift.hold();
          setTrial(draw());
          setPlaced(true);
        }}
      />
    );
  }

  const apart = Math.max(6.2 * trial.gap, 0.27 * side * dpr) / dpr;
  return (
    <div className="grid justify-items-center gap-6">
      <div className="flex">
        {[trial.redLeft, !trial.redLeft].map((red, i) => (
          <button
            key={i}
            type="button"
            onClick={() => answer(red)}
            aria-label={`The ${i ? "right" : "left"} side, ${red ? "red" : "green"}, is sharper`}
            className="relative cursor-pointer touch-manipulation overflow-hidden outline-offset-4"
            style={{ width: side, height: side, background: red ? TINTS.red : TINTS.green }}
          >
            {!waiting &&
              SPOTS.map(([x, y], k) => (
                <span key={k} className="absolute top-1/2 left-1/2 mix-blend-multiply" style={{ transform: `translate(-50%, -50%) translate(${x * apart}px, ${y * apart}px)` }}>
                  <RingPicture gap={trial.gap} direction={trial.directions[k]} background={1} ink={0} dpr={dpr} />
                </span>
              ))}
          </button>
        ))}
      </div>
      <button type="button" className="button bg-limbus text-white hover:bg-iris" onClick={() => answer(false)}>
        Both the same
      </button>
      <Progress share={progress}>On which side are the rings sharper and blacker? Tap it. {reminder(eye, distance)}</Progress>
    </div>
  );
}
