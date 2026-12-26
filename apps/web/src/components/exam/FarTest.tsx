"use client";

import { useEffect, useRef, useState } from "react";
import type { Look } from "@/lib/sight/focus";
import { FAR } from "@/lib/sight/plan";
import { startPointer, startTether, type Body } from "@/lib/sight/pose";
import { finestLogMar } from "@/lib/sight/screen";
import { startSearch, type Threshold } from "@/lib/sight/threshold";
import { closeCamera, openCamera, watchArms } from "./camera/tracker";
import { Mirror } from "./camera/Mirror";
import { chime, say, wakeSpeaker } from "./camera/voice";
import { Dial, DIAL_ROOM } from "./Dial";
import { fitGap, PAPER_TONE, PAUSE_MS } from "./RingTest";
import { RingPicture } from "./RingPicture";
import { other, type Eye } from "./tests";
import { useViewport } from "./useViewport";

/** In centimeters. Beyond two meters an eye focuses almost as if it looked at the horizon. */
const [NEAREST, USUAL, FARTHEST] = [200, 300, 600];
const UP = 2;

type Step = "setup" | "loading" | "trouble" | "stand" | "rings" | "change";
export type FarFound = Record<Eye, { far: Threshold; looks: Look[] }>;

/** Rings seen from across the room. Nobody can reach a key from there, so they point with an arm, or call out to a helper. */
export function FarTest({ pixelsPerMm, onDone }: { pixelsPerMm: number; onDone: (found: FarFound) => void }) {
  const [step, setStep] = useState<Step>("setup");
  const [typed, setTyped] = useState(String(USUAL));
  const [eye, setEye] = useState<Eye>("right");
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);
  const [body, setBody] = useState<Body | null>(null);
  const [aim, setAim] = useState<{ direction: number; share: number } | null>(null);
  const found = useRef<Partial<FarFound>>({});
  const [tether] = useState(startTether);
  const [tooClose, setTooClose] = useState(false);
  const onPoint = useRef((_: number) => {});
  const centimeters = Number(typed);
  const known = centimeters >= NEAREST && centimeters <= FARTHEST;

  useEffect(() => {
    if (!video) return;
    const stop = new AbortController();
    const pointer = startPointer();
    watchArms(video, stop.signal, (seen, now) => {
      const { towards, held, answer } = pointer.see(seen, now);
      setBody(seen);
      setTooClose(tether.closer(seen, now));
      setAim(towards === null ? null : { direction: towards, share: held });
      if (answer !== null) onPoint.current(answer);
    })
      .then(() => setStep((step) => (step === "loading" ? "stand" : step)))
      .catch(() => setStep("trouble"));
    return () => {
      stop.abort();
      closeCamera(video);
    };
  }, [video, tether]);

  async function useCamera() {
    wakeSpeaker();
    setStep("loading");
    try {
      setVideo(await openCamera());
    } catch {
      setStep("trouble");
    }
  }

  function begin() {
    tether.hold();
    chime();
    setStep("rings");
  }

  useEffect(() => {
    if (step === "stand" && video) say("Walk back to your spot. Cover your left eye. Then point straight up with your other arm.");
    if (step === "change" && video) say("Now cover your right eye. Then point straight up with your other arm.");
  }, [step, video]);

  useEffect(() => {
    if (step === "stand" || step === "change") onPoint.current = (direction) => direction === UP && begin();
  });

  if (step === "setup" || step === "trouble") {
    return (
      <form
        className="grid w-full max-w-5xl items-center gap-x-16 gap-y-8 beside:grid-cols-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (known) void useCamera();
        }}
      >
        <ArmPicture />
        <div>
          <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">Now from across the room</h2>
          <div className="mt-5 grid max-w-[48ch] gap-3 text-lg">
            {step === "trouble" ? (
              <p role="alert" className="border-l-4 border-vessel pl-4">
                The camera didn’t start. Allow this page to use it in your browser’s address bar and try again, or have somebody help you.
              </p>
            ) : (
              <p>
                Stand the screen at the height of your eyes and walk back. You’ll cover one eye with one hand and point your other arm to
                where the ring’s gap is. The camera reads it. Its picture stays on this device.
              </p>
            )}
          </div>
          <label className="mt-5 flex flex-wrap items-baseline gap-x-3 text-xl">
            You’ll stand
            <input
              type="number"
              required
              inputMode="numeric"
              min={NEAREST}
              max={FARTHEST}
              value={typed}
              onChange={(event) => setTyped(event.target.value)}
              aria-describedby="far-help"
              className="w-[3.6ch] border-b-4 border-limbus bg-transparent text-5xl font-bold tracking-tight tabular-nums outline-none [appearance:textfield] focus-visible:border-vessel [&::-webkit-inner-spin-button]:appearance-none"
            />
            centimeters away
          </label>
          <p id="far-help" className="mt-2 max-w-[48ch] text-base">
            Three meters is best, two is enough. Measure it once: ten sheets of paper laid end to end are about 3 meters.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <button type="submit" data-main className="button bg-limbus text-white hover:bg-iris">
              Turn on the camera
            </button>
            <button
              type="button"
              disabled={!known}
              className="button bg-tear hover:brightness-94"
              onClick={() => {
                setVideo(null);
                setStep("stand");
              }}
            >
              Somebody helps me
            </button>
          </div>
        </div>
      </form>
    );
  }

  if (step === "loading") return <p className="text-3xl font-bold tracking-tight">Starting the camera…</p>;

  if (step === "stand" || step === "change") {
    return (
      <div className="grid w-full max-w-6xl items-center gap-x-16 gap-y-8 beside:grid-cols-2">
        {video ? <Mirror video={video} body={body} className="w-full" /> : <ArmPicture />}
        <div>
          <h2 className="text-5xl leading-none font-bold tracking-tight lg:text-7xl">Cover your {other(eye)} eye</h2>
          {video ? (
            <p className="mt-6 text-3xl leading-tight">
              {body ? "Point straight up with your other arm to begin. Lower it after every answer." : "Step back until the picture shows your head and both arms."}
            </p>
          ) : (
            <>
              <p className="mt-6 max-w-[40ch] text-xl">
                Stand {centimeters} centimeters away and call out where the gap is: left, right, up, or the two corners between them. If you
                can’t tell, guess. Your helper taps that side, or presses the arrow keys, two at once for corners.
              </p>
              <button type="button" autoFocus onClick={begin} className="button mt-7 bg-limbus text-white hover:bg-iris">
                Start
              </button>
            </>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="grid justify-items-center gap-4">
      <FarRings
        key={eye}
        distance={10 * centimeters}
        pixelsPerMm={pixelsPerMm}
        aim={aim}
        paused={tooClose}
        onPoint={onPoint}
        onDone={(far, looks) => {
          found.current[eye] = { far, looks };
          if (eye === "left") return onDone(found.current as FarFound);
          setEye("left");
          setStep("change");
        }}
      />
      <p className="text-xl" aria-live="polite">
        {tooClose ? "You’ve moved closer. Step back to where you started." : "Where is the gap? Can’t tell? Guess."}
      </p>
      {video && (
        <div className="fixed bottom-4 left-4 w-36 sm:w-56">
          <Mirror video={video} body={body} />
        </div>
      )}
    </div>
  );
}

interface FarRingsProps {
  distance: number;
  pixelsPerMm: number;
  aim: { direction: number; share: number } | null;
  paused: boolean;
  onPoint: { current: (direction: number) => void };
  onDone: (far: Threshold, looks: Look[]) => void;
}

function FarRings({ distance, pixelsPerMm, aim, paused, onPoint, onDone }: FarRingsProps) {
  const { width, height, dpr } = useViewport();
  const size = Math.min(0.94 * width, 0.76 * height);
  const largest = (DIAL_ROOM * size * dpr) / 5.4;
  const [search] = useState(() => {
    const floor = finestLogMar(distance, pixelsPerMm);
    return startSearch({ ...FAR, max: Math.min(FAR.max, floor + Math.log10(largest)), floor });
  });
  const pick = () => ({ direction: Math.floor(FAR.choices * Math.random()), ...fitGap(search.next(), distance, pixelsPerMm, largest) });
  const [trial, setTrial] = useState(pick);
  const [waiting, setWaiting] = useState(false);
  const looks = useRef<Look[]>([]);
  const pause = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(pause.current), []);

  function answer(direction: number) {
    if (waiting || paused) return;
    const right = direction === trial.direction;
    search.answer(trial.level, right);
    looks.current.push({ distance, level: trial.level, choices: FAR.choices, right });
    chime();
    setWaiting(true);
    pause.current = setTimeout(() => {
      if (search.done()) return onDone(search.result(), looks.current);
      setTrial(pick());
      setWaiting(false);
    }, PAUSE_MS);
  }
  useEffect(() => {
    onPoint.current = answer;
  });

  return (
    // The dial has no lower part, so its empty space can go.
    <div style={{ marginBottom: -0.13 * size }}>
      <Dial size={size} choices={5} tone={PAPER_TONE} aim={waiting ? null : aim} onAnswer={answer}>
        {!waiting && <RingPicture gap={trial.gap} direction={trial.direction} background={1} ink={0} dpr={dpr} />}
      </Dial>
    </div>
  );
}

/** Somebody covers one eye and points to the upper right, where the gap of the ring is. */
function ArmPicture() {
  return (
    <svg viewBox="0 0 420 330" role="img" aria-label="Somebody covers one eye with a hand and points with the other arm to where a ring on a screen opens." className="w-full max-w-md" fill="none" strokeLinecap="round" strokeLinejoin="round">
      <rect x="262" y="26" width="150" height="104" rx="4" fill="#fff" stroke="#10252c" strokeWidth="6" />
      <path d="M337 130v26M306 158h62" stroke="#10252c" strokeWidth="6" />
      <g transform="translate(337 78) rotate(-45) scale(11)">
        <path d="M1.414 -0.5A1.5 1.5 0 1 0 1.414 0.5H2.449A2.5 2.5 0 1 1 2.449 -0.5Z" fill="#000" />
      </g>
      <path d="M40 326c0-70 18-112 70-116s74 42 76 116" fill="#38625f" />
      <circle cx="112" cy="146" r="44" fill="#e0b48c" />
      <path d="M70 138c-4-40 22-56 46-54s42 18 38 46c-18-14-54-14-84 8Z" fill="#10252c" />
      <circle cx="128" cy="148" r="5" fill="#10252c" />
      <path d="M60 238L36 186L88 152" stroke="#38625f" strokeWidth="30" />
      <circle cx="94" cy="149" r="15" fill="#e0b48c" />
      <path d="M164 240L206 190" stroke="#38625f" strokeWidth="32" />
      <path d="M206 190L244 142" stroke="#e0b48c" strokeWidth="22" />
    </svg>
  );
}
