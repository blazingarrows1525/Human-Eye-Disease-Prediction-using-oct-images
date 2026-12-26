"use client";

import { useEffect, useRef, useState } from "react";
import { makePlate } from "@/lib/sight/draw";
import type { Axis } from "@/lib/sight/light";
import { AXES, colorSearch, judgeColor, type ColorAnswer } from "@/lib/sight/plan";
import { degreesToMm, type Setup } from "@/lib/sight/screen";
import { startSearch } from "@/lib/sight/threshold";
import { Dial, DIAL_ROOM } from "./Dial";
import { PlatePicture } from "./PlatePicture";
import { Progress } from "./Progress";
import { dialSize } from "./RingTest";
import { useViewport } from "./useViewport";

/** The ring then has a gap of 1.4 degrees, much like the test this one follows. */
const PLATE_DEGREES = 9;

export function ColorTest({ setup, onDone }: { setup: Setup; onDone: (answer: Record<Axis, ColorAnswer>) => void }) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const [searches] = useState(() => AXES.map((axis) => ({ axis, search: startSearch(colorSearch(axis)) })));

  function pick() {
    const open = searches.filter(({ search }) => !search.done());
    const { axis, search } = open[Math.floor(open.length * Math.random())];
    const level = search.next();
    const direction = 2 * Math.floor(4 * Math.random());
    return { search, level, direction, dots: makePlate({ axis, step: 10 ** level, direction, roll: Math.random }) };
  }
  const [trial, setTrial] = useState(pick);
  const [progress, setProgress] = useState(0);
  const [paused, setPaused] = useState(false);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (paused) return;
    trial.search.answer(trial.level, direction === trial.direction);
    setProgress(searches.reduce((sum, { search }) => sum + search.progress(), 0) / searches.length);
    setPaused(true);
    pause.current = setTimeout(() => {
      if (searches.every(({ search }) => search.done())) {
        const answers = searches.map(({ axis, search }) => [axis, judgeColor(axis, search.result())]);
        return onDone(Object.fromEntries(answers) as Record<Axis, ColorAnswer>);
      }
      setTrial(pick());
      setPaused(false);
    }, 260);
  }

  return (
    <div className="grid justify-items-center gap-6">
      <Dial size={size} choices={4} tone={{ rest: "#26363b", chosen: "#dbe4e7" }} onAnswer={answer}>
        {!paused && (
          <PlatePicture
            dots={trial.dots}
            size={Math.min(degreesToMm(PLATE_DEGREES, setup.distance) * setup.pixelsPerMm, DIAL_ROOM * size * viewport.dpr)}
            dpr={viewport.dpr}
          />
        )}
      </Dial>
      <Progress share={progress}>Where does the colored ring open? Can’t tell? Guess.</Progress>
    </div>
  );
}
