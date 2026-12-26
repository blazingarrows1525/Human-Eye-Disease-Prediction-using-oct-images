"use client";

import { useState } from "react";
import type { Focus, Power } from "@/lib/sight/focus";
import { judgeLines, ROUNDS, SPOKES, type Fan, type LinesAnswer } from "@/lib/sight/lines";
import { degreesToMm, type Setup } from "@/lib/sight/screen";
import { HiddenLines } from "./HiddenLines";
import { dialSize } from "./RingTest";
import type { Eye } from "./tests";
import { useViewport } from "./useViewport";

const STEP = 180 / SPOKES;
/** As thick as the strokes of a letter somebody with typical sight can just read twice over, in degrees. */
const STROKE = 2.5 / 60;

interface LinesTestProps {
  eye: Eye;
  setup: Setup;
  /** What the rings have told about this eye so far. */
  known: Focus;
  lens?: number;
  distanceNow: () => number | null;
  onDone: (answer: LinesAnswer, power?: Power) => void;
}

/** First whether one direction looks darker than the others, then how many diopters lie between the two. */
export function LinesTest({ eye, setup, known, lens = 0, distanceNow, onDone }: LinesTestProps) {
  const [direction, setDirection] = useState<number | null>(null);
  if (direction === null) return <FanTest setup={setup} onDone={(fan) => (fan.direction === null ? onDone(fan) : setDirection(fan.direction))} />;
  return (
    <HiddenLines
      eye={eye}
      setup={setup}
      known={known}
      lens={lens}
      direction={direction}
      distanceNow={distanceNow}
      onDone={({ cylinder, middle }) =>
        onDone({ astigmatism: true, direction, cylinder }, { glasses: middle.value, low: middle.low, high: middle.high })
      }
    />
  );
}

/** A fan of equal lines, turned a little each time. */
function FanTest({ setup, onDone }: { setup: Setup; onDone: (answer: Fan) => void }) {
  const viewport = useViewport();
  const size = dialSize(viewport);
  const [picks, setPicks] = useState<(number | null)[]>([]);
  const [turns] = useState(() => Array.from({ length: ROUNDS }, () => STEP * Math.random()));
  const turn = turns[Math.min(picks.length, ROUNDS - 1)];
  const stroke = (100 / size) * Math.max(1.5, (degreesToMm(STROKE, setup.distance) * setup.pixelsPerMm) / viewport.dpr);

  function choose(pick: number | null) {
    const all = [...picks, pick];
    // Lines that look alike once are no evidence, and the rest would only waste time.
    if (all.length === ROUNDS || pick === null) return onDone(judgeLines(all));
    setPicks(all);
  }

  return (
    <div className="grid justify-items-center gap-6 text-center">
      <svg viewBox="-50 -50 100 100" style={{ width: size, height: size }} className="touch-manipulation select-none">
        {Array.from({ length: SPOKES }, (_, i) => turn + i * STEP).map((angle) => (
          <g
            key={angle}
            role="button"
            tabIndex={0}
            aria-label={`The line at ${Math.round(angle)} degrees`}
            onClick={() => choose(angle)}
            onKeyDown={(event) => {
              if (event.key !== "Enter" && event.key !== " ") return;
              event.preventDefault();
              choose(angle);
            }}
            transform={`rotate(${-angle})`}
            className="group cursor-pointer outline-none"
          >
            {[0, 180].map((side) => (
              <g key={side} transform={`rotate(${side})`}>
                <path d="M12 -1.5L48 -6V6L12 1.5Z" fill="#dbe4e7" className="opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" />
                <path d="M12 0H46" stroke="#000" strokeWidth={stroke} />
              </g>
            ))}
          </g>
        ))}
      </svg>
      <p className="max-w-[44ch]">
        Look at the middle. Does one line look darker or sharper than the others? Tap it.{" "}
        <span className="tabular-nums">
          Round {picks.length + 1} of {ROUNDS}.
        </span>
      </p>
      <button type="button" className="button bg-limbus text-white hover:bg-iris" onClick={() => choose(null)}>
        All look the same
      </button>
    </div>
  );
}
