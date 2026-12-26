"use client";

import { useEffect, useRef, useState } from "react";
import { PAPER, startFocus, type Focus, type Look } from "@/lib/sight/focus";
import { finestLogMar, type Setup } from "@/lib/sight/screen";
import { Dial, DIAL_ROOM } from "./Dial";
import { Progress } from "./Progress";
import { RingPicture } from "./RingPicture";
import { dialSize, fitGap, PAPER_TONE, PAUSE_MS } from "./RingTest";
import { useViewport } from "./useViewport";

/** Rings at one distance before the paper is used again. */
const BLOCK = 8;
const SIDES = ["the short side", "the long side", "twice the long side"];
/** Countries that print on US letter paper. */
const LETTER = /-(US|CA|MX|PH|CL|CO)$/;

interface GlassesTestProps {
  setup: Setup;
  /** Every ring this eye has already answered, near and far. */
  before: Look[];
  onDone: (focus: Focus) => void;
}

/** Rings from as close as a sheet of paper is wide. The distance where they turn sharp tells the power of the glasses. */
export function GlassesTest({ setup, before, onDone }: GlassesTestProps) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const largest = (DIAL_ROOM * size * viewport.dpr) / 5.4;
  const [paper, setPaper] = useState<keyof typeof PAPER>(() => (LETTER.test(navigator.language) ? "letter" : "a4"));
  const [focus] = useState(() => startFocus(before));
  const finest = (distance: number) => finestLogMar(distance, setup.pixelsPerMm);
  const best = () => PAPER[paper].indexOf(focus.next(PAPER[paper], finest).distance);
  const [side, setSide] = useState(best);
  const [placed, setPlaced] = useState(false);
  const distance = PAPER[paper][side];

  function pick() {
    const { level } = focus.next([distance], finest);
    return { direction: Math.floor(8 * Math.random()), ...fitGap(level, distance, setup.pixelsPerMm, largest) };
  }
  const [trial, setTrial] = useState(pick);
  const [progress, setProgress] = useState(0);
  const [waiting, setWaiting] = useState(false);
  const asked = useRef(0);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (waiting) return;
    focus.answer({ distance, level: trial.level, choices: 8, right: direction === trial.direction });
    asked.current++;
    setProgress(focus.progress());
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (focus.done()) return onDone(focus.result());
      setWaiting(false);
      if (asked.current % BLOCK) return setTrial(pick());
      const next = best();
      setPlaced(next === side);
      if (next === side) setTrial(pick());
      setSide(next);
    }, PAUSE_MS);
  }

  if (!placed) {
    return (
      <div className="grid w-full max-w-5xl items-center gap-x-16 gap-y-8 beside:grid-cols-2">
        <PaperPicture side={side} />
        <div>
          <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
            {asked.current ? "Now" : "First"} from {SIDES[side]} of a sheet of paper
          </h2>
          <div className="mt-5 grid max-w-[46ch] gap-3 text-lg">
            <p>
              Hold {side === 2 ? "two sheets end to end" : "the sheet"} between the screen and the corner of your eye, so that {SIDES[side]}{" "}
              just fits. That is {Math.round(distance / 10)} centimeters. Then put the paper down and stay there.
            </p>
            <p>If a ring is blurry, that’s fine. Guess, and don’t move closer.</p>
          </div>
          <button
            type="button"
            autoFocus
            data-main
            onClick={() => {
              setTrial(pick());
              setPlaced(true);
            }}
            className="button mt-7 bg-limbus text-white hover:bg-iris"
          >
            I’m there
          </button>
          {!asked.current && (
            <p className="mt-6 text-base">
              Your paper is {paper === "a4" ? "A4" : "US letter"}, right?{" "}
              <button type="button" className="link" onClick={() => setPaper(paper === "a4" ? "letter" : "a4")}>
                No, it’s {paper === "a4" ? "US letter" : "A4"}
              </button>
            </p>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="grid justify-items-center gap-6">
      <Dial size={size} choices={8} tone={PAPER_TONE} onAnswer={answer}>
        {!waiting && <RingPicture gap={trial.gap} direction={trial.direction} background={1} ink={0} dpr={viewport.dpr} />}
      </Dial>
      <Progress share={progress}>Stay {Math.round(distance / 10)} centimeters away. Can’t tell? Guess.</Progress>
    </div>
  );
}

/** An eye, a sheet of paper and a screen from the side. */
function PaperPicture({ side }: { side: number }) {
  const length = [118, 168, 330][side];
  const [eye, sheet] = [388, side === 2 ? length / 2 : length];
  return (
    <svg viewBox="0 0 480 300" role="img" aria-label={`A sheet of paper reaches from the screen to the eye with ${SIDES[side]}.`} className="w-full max-w-lg">
      <path d={`M${eye - length - 7} 30V210`} stroke="#10252c" strokeWidth="14" />
      {Array.from({ length: length / sheet }, (_, i) => (
        <rect key={i} x={eye - length + i * sheet + 1} y="120" width={sheet - 2} height={side === 0 ? 168 : 118} fill="#dbe4e7" stroke="#38625f" strokeWidth="2" />
      ))}
      <path d={`M${eye - length} 104H${eye}M${eye - length} 95v18M${eye} 95v18`} stroke="#a8201a" strokeWidth="4" />
      <circle cx={eye + 44} cy="82" r="44" fill="#fff" stroke="#10252c" strokeWidth="5" />
      <path d={`M${eye + 5} 62a30 28 0 0 0 0 40`} fill="#dbe4e7" stroke="#10252c" strokeWidth="3" />
      <path d={`M${eye + 13} 60v13M${eye + 13} 91v13`} stroke="#38625f" strokeWidth="6" />
    </svg>
  );
}
