"use client";

import { useEffect, useRef, useState } from "react";
import { startFocus, type Answer, type Look } from "@/lib/sight/focus";
import { finestLogMar, type Setup } from "@/lib/sight/screen";
import { Dial, DIAL_ROOM } from "./Dial";
import { PaperStep, reminder, startDrift, usePaper } from "./PaperStep";
import { Progress } from "./Progress";
import { RingPicture } from "./RingPicture";
import { dialSize, fitGap, PAPER_TONE, PAUSE_MS } from "./RingTest";
import type { Eye } from "./tests";
import { useViewport } from "./useViewport";

/** Rings from one distance before the paper is used again. */
const BLOCK = 8;

interface RingsByPaperProps {
  eye: Eye;
  setup: Setup;
  /** Everything this eye has already answered. It decides what is worth asking. */
  before: Answer[];
  rounds: number;
  /** Whether to look for the power for distance, or for what reading glasses have to add. */
  wanted?: "glasses" | "add";
  /** The power of reading glasses in front of the eye. */
  lens?: number;
  distanceNow: () => number | null;
  onDone: (looks: Look[]) => void;
}

/** Rings from a few known distances, as close as half a sheet of paper. Where they turn sharp tells the power. */
export function RingsByPaper({ eye, setup, before, rounds, wanted, lens = 0, distanceNow, onDone }: RingsByPaperProps) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const largest = (DIAL_ROOM * size * viewport.dpr) / 5.4;
  const ruler = usePaper();
  const [focus] = useState(() => startFocus(before, { rounds, wanted }));
  const finest = (distance: number) => finestLogMar(distance, setup.pixelsPerMm);
  const best = () => ruler.distances.indexOf(focus.next(ruler.distances, finest, lens).distance);
  const [place, setPlace] = useState(best);
  const distance = ruler.distances[place];
  const [placed, setPlaced] = useState(false);
  const [drift] = useState(() => startDrift(distanceNow));
  const looks = useRef<Look[]>([]);

  function pick() {
    const at = drift.correct(distance);
    const { level } = focus.next([at], finest, lens);
    return { distance: at, direction: Math.floor(8 * Math.random()), ...fitGap(level, at, setup.pixelsPerMm, largest) };
  }
  const [trial, setTrial] = useState(pick);
  const [progress, setProgress] = useState(0);
  const [waiting, setWaiting] = useState(false);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (waiting) return;
    const look: Look = { distance: trial.distance, level: trial.level, choices: 8, right: direction === trial.direction, ...(lens && { lens }) };
    focus.answer(look);
    looks.current.push(look);
    setProgress(focus.progress());
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (focus.done()) return onDone(looks.current);
      setWaiting(false);
      if (looks.current.length % BLOCK === 0) {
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
        first={!looks.current.length}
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
    <div className="grid justify-items-center gap-6">
      <Dial size={size} choices={8} tone={PAPER_TONE} onAnswer={answer}>
        {!waiting && <RingPicture gap={trial.gap} direction={trial.direction} background={1} ink={0} dpr={viewport.dpr} />}
      </Dial>
      <Progress share={progress}>{reminder(eye, distance)} Can’t tell? Guess.</Progress>
    </div>
  );
}
