"use client";

import { useEffect, useRef, useState } from "react";
import { blindSpotDistance, distanceToTest, finestLogMar, snellen } from "@/lib/sight/screen";
import { useViewport } from "./useViewport";

const SWEEPS = 5;
const SPEED = 28; // mm per second
/** Between a phone held close and a screen across the room, in centimeters. */
const [NEAREST, FARTHEST] = [20, 600];
/** A phone held upright is too narrow for the dot to get as far as the blind spot. */
const ROOM_NEEDED = 105;

const middle = (numbers: number[]) => [...numbers].sort((a, b) => a - b)[Math.floor(numbers.length / 2)];

interface DistanceProps {
  pixelsPerMm: number;
  /** `watched` asks for the camera to keep an eye on the distance. */
  onDone: (millimeters: number, watched: boolean) => void;
}

/**
 * Finds out how far away somebody sits. Where the optic nerve leaves the eye there is nothing to see with, always at the
 * same angle, so the place where a dot vanishes gives the distance away.
 */
export function Distance({ pixelsPerMm, onDone }: DistanceProps) {
  const { width, dpr } = useViewport();
  const mm = pixelsPerMm / dpr;
  const tooNarrow = width / mm < ROOM_NEEDED;
  const [step, setStep] = useState<"brief" | "sweep" | "confirm">("brief");
  const [typed, setTyped] = useState("");
  const [measured, setMeasured] = useState(false);
  const [watched, setWatched] = useState(false);

  if (step === "sweep") {
    return (
      <Sweeps
        mm={mm}
        onMeasured={(distance) => {
          setTyped(String(Math.round(distance / 10)));
          setMeasured(true);
          setStep("confirm");
        }}
        onStop={() => setStep("brief")}
      />
    );
  }

  if (step === "confirm") {
    const centimeters = Number(typed);
    const known = centimeters >= NEAREST && centimeters <= FARTHEST;
    const finest = known ? finestLogMar(10 * centimeters, pixelsPerMm) : 0;
    return (
      <form
        className="grid w-full max-w-xl grid-cols-[minmax(0,1fr)] gap-6"
        onSubmit={(event) => {
          event.preventDefault();
          if (known) onDone(10 * centimeters, watched);
        }}
      >
        <h2 className="text-3xl leading-tight font-bold tracking-tight sm:text-4xl">
          {measured ? "Your eyes are this far from the screen" : "How far are your eyes from the screen?"}
        </h2>
        <label className="flex flex-wrap items-baseline gap-x-3 text-2xl">
          <input
            type="number"
            autoFocus
            required
            inputMode="numeric"
            min={NEAREST}
            max={FARTHEST}
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            aria-label="Distance in centimeters"
            className="w-[3.6ch] border-b-4 border-limbus bg-transparent text-7xl font-bold tracking-tight tabular-nums outline-none [appearance:textfield] focus-visible:border-vessel [&::-webkit-inner-spin-button]:appearance-none"
          />
          centimeters
          {known && <span className="text-lg text-limbus/75">({Math.round(centimeters / 2.54)} inches)</span>}
        </label>
        <p className="text-lg">
          {measured
            ? "If you have a tape measure, check it and correct the number."
            : "Measure from the screen to the corner of your eye with a tape measure. A sheet of letter paper is 28 centimeters long."}{" "}
          Then stay put: leaning in by a hand’s width makes your eyes look a whole chart line better than they are.
        </p>
        {known && finest > -0.05 && (
          <p className="text-lg">
            From here your screen can only test down to {snellen(finest).feet}. To test sharper sight than that, sit{" "}
            {Math.ceil(distanceToTest(-0.1, pixelsPerMm) / 50) * 5} centimeters away and measure again.
          </p>
        )}
        <label className="flex cursor-pointer items-start gap-4 bg-white p-5 text-lg">
          <input type="checkbox" checked={watched} onChange={(event) => setWatched(event.target.checked)} className="mt-1 size-5 shrink-0 accent-iris" />
          <span>
            Let the camera watch my distance. Then the rings grow and shrink with you when you lean in or back, which makes the result more
            accurate. Its picture never leaves this device.
          </span>
        </label>
        <div className="flex flex-wrap gap-3">
          <button type="submit" className="button bg-limbus text-white hover:bg-iris">
            Go on
          </button>
          <button type="button" className="button bg-tear hover:brightness-94" onClick={() => setStep("brief")}>
            {measured ? "Measure again" : "Back"}
          </button>
        </div>
      </form>
    );
  }

  return (
    <div className="grid w-full max-w-5xl items-center gap-x-16 gap-y-8 beside:grid-cols-2">
      <BlindSpotPicture />
      <div>
        <h2 className="text-3xl leading-tight font-bold tracking-tight sm:text-4xl">Your blind spot can measure the distance</h2>
        {tooNarrow ? (
          <p className="mt-4 text-lg">
            Turn your phone sideways to measure, then turn it back. Or type how far it is from your eyes. Standing it up against
            something is best.
          </p>
        ) : (
          <ol className="mt-4 grid list-decimal gap-2 pl-6 text-lg">
            <li>Sit the way you’ll sit for the test.</li>
            <li>
              Cover your <strong>right</strong> eye.
            </li>
            <li>Keep looking at the black square while a red dot moves away from it.</li>
            <li>Press the space bar, or tap, the moment the dot vanishes. It happens {SWEEPS} times.</li>
          </ol>
        )}
        <div className="mt-7 flex flex-wrap gap-3">
          {!tooNarrow && (
            <button type="button" autoFocus className="button bg-limbus text-white hover:bg-iris" onClick={() => setStep("sweep")}>
              Start the dot
            </button>
          )}
          <button
            type="button"
            className={`button ${tooNarrow ? "bg-limbus text-white hover:bg-iris" : "bg-tear hover:brightness-94"}`}
            onClick={() => {
              setTyped("");
              setStep("confirm");
            }}
          >
            Type the distance
          </button>
        </div>
      </div>
    </div>
  );
}

function Sweeps({ mm, onMeasured, onStop }: { mm: number; onMeasured: (distance: number) => void; onStop: () => void }) {
  const track = useRef<HTMLDivElement>(null);
  const dot = useRef<HTMLDivElement>(null);
  const [count, setCount] = useState(0);
  const [missed, setMissed] = useState(false);
  const measured = useRef<number[]>([]);
  const finish = useRef(onMeasured);
  useEffect(() => {
    finish.current = onMeasured;
  });

  useEffect(() => {
    if (missed) return;
    const room = (track.current?.clientWidth ?? 0) / mm - 14;
    // A different start each time keeps people from pressing to a rhythm.
    const start = 22 + 18 * Math.random();
    let offset = start;
    let began: number | null = null;
    let frame = requestAnimationFrame(function move(now) {
      began ??= now + 500;
      offset = start + (SPEED * Math.max(0, now - began)) / 1000;
      if (dot.current) dot.current.style.transform = `translateX(${-offset * mm}px)`;
      if (offset > room) setMissed(true);
      else frame = requestAnimationFrame(move);
    });

    function press(event: Event) {
      if (event instanceof KeyboardEvent && (event.key !== " " || event.repeat)) return;
      if (event.target instanceof Element && event.target.closest("button")) return;
      event.preventDefault();
      if (offset < start + 6) return;
      measured.current.push(blindSpotDistance(offset));
      if (measured.current.length === SWEEPS) finish.current(middle(measured.current));
      else setCount(measured.current.length);
    }
    window.addEventListener("keydown", press);
    window.addEventListener("pointerdown", press);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("keydown", press);
      window.removeEventListener("pointerdown", press);
    };
  }, [count, missed, mm]);

  if (missed) {
    return (
      <div className="grid max-w-xl gap-5">
        <h2 className="text-3xl leading-tight font-bold tracking-tight sm:text-4xl">The dot got to the edge</h2>
        <p className="text-lg">
          Move a little closer to the screen, keep your right eye covered, and look only at the square. The dot vanishes off to the
          left while you’re not looking at it.
        </p>
        <div className="flex flex-wrap gap-3">
          <button type="button" autoFocus className="button bg-limbus text-white hover:bg-iris" onClick={() => setMissed(false)}>
            Try again
          </button>
          <button type="button" className="button bg-tear hover:brightness-94" onClick={onStop}>
            Type the distance instead
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="grid w-full gap-16 text-center">
      <p className="text-xl">
        Right eye covered. Look at the <strong>black square</strong>.
      </p>
      <div ref={track} className="relative h-24 w-full">
        <div className="absolute top-1/2 right-0 -translate-y-1/2 bg-pupil" style={{ width: 8 * mm, height: 8 * mm }} />
        <div ref={dot} className="absolute top-1/2 right-0 -mt-[4mm]" style={{ width: 8 * mm, height: 8 * mm, marginTop: -4 * mm }}>
          <div className="h-full w-full rounded-full bg-vessel" />
        </div>
      </div>
      <p className="text-xl">
        Press space or tap when the red dot vanishes.{" "}
        <span className="tabular-nums">
          {count + 1} of {SWEEPS}
        </span>
      </p>
    </div>
  );
}

/** The left eye and the screen, seen from above. */
function BlindSpotPicture() {
  return (
    <svg
      viewBox="0 0 420 340"
      role="img"
      aria-label="An eye looks at a square. Light from a dot to its left lands on the optic nerve, where the eye can’t see."
      className="w-full max-w-md"
    >
      <path d="M60 30H400" stroke="#10252c" strokeWidth="8" />
      <path d="M318 294l9 34h18l-9-44z" fill="#e0b48c" stroke="#10252c" strokeWidth="4" strokeLinejoin="round" />
      <circle cx="300" cy="246" r="54" fill="#fff" stroke="#10252c" strokeWidth="5" />
      <path d="M270 201a32 26 0 0 1 60 0" fill="#dbe4e7" stroke="#10252c" strokeWidth="3" />
      <path d="M274 208h17M309 208h17" stroke="#38625f" strokeWidth="7" />
      <path d="M300 34V297" stroke="#10252c" strokeWidth="2.5" strokeDasharray="1 7" strokeLinecap="round" />
      <path d="M233 34L328 292" stroke="#a8201a" strokeWidth="2.5" />
      <rect x="291" y="8" width="18" height="18" fill="#000" />
      <circle cx="233" cy="17" r="9" fill="#a8201a" />
      <circle cx="328" cy="292" r="5" fill="#a8201a" />
      <text x="60" y="58" fontSize="17" fill="currentColor">
        Screen
      </text>
      <text x="352" y="312" fontSize="17" fill="currentColor">
        Optic
        <tspan x="352" dy="20">
          nerve
        </tspan>
      </text>
    </svg>
  );
}
