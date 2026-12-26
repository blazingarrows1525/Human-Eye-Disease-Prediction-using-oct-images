"use client";

import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Results } from "@/lib/sight/advice";
import type { Setup } from "@/lib/sight/screen";
import { Accuracy } from "./Accuracy";
import { Brief, EyesPicture } from "./Brief";
import { CardSize } from "./CardSize";
import { ColorTest } from "./ColorTest";
import { Distance } from "./Distance";
import { FourTests, type TestName } from "./FourTests";
import { GridTest } from "./GridTest";
import { LensChart } from "./LensChart";
import { SamplePlate } from "./PlatePicture";
import { Report } from "./Report";
import { GRAY, RingTest } from "./RingTest";
import { WarpedGrid } from "./WarpedGrid";

export type Eye = "right" | "left";
type Stage = { name: "card" | "distance" | "contrast" | "color" } | { name: "sharpness" | "grid"; eye: Eye };

const STAGES: Record<TestName, Stage[]> = {
  sharpness: [
    { name: "sharpness", eye: "right" },
    { name: "sharpness", eye: "left" },
  ],
  contrast: [{ name: "contrast" }],
  color: [{ name: "color" }],
  grid: [
    { name: "grid", eye: "right" },
    { name: "grid", eye: "left" },
  ],
};
const ALL: TestName[] = ["sharpness", "contrast", "color", "grid"];

const ROWS = [
  { text: "TEST", wide: 0.2, tall: 0.115 },
  { text: "YOUR EYES", wide: 0.115, tall: 0.062 },
  { text: "HOW SHARP HOW FAINT", wide: 0.055, tall: 0.026 },
  { text: "WHICH COLORS WHAT IS MISSING", wide: 0.034, tall: 0.0165 },
  { text: "YOU NEEDED THE LENS TO READ THIS LINE", wide: 0.02, tall: 0.0105 },
];
const PLACE = { wide: { x: 0.67, y: 0.5 }, tall: { x: 0.5, y: 0.31 } };

const cover = (eye: Eye) => (eye === "right" ? "left" : "right");

export function Exam() {
  const [stages, setStages] = useState<Stage[]>([]);
  const [at, setAt] = useState(0);
  const [pixelsPerMm, setPixelsPerMm] = useState<number | null>(null);
  const [distance, setDistance] = useState<number | null>(null);
  const [results, setResults] = useState<Results>({});
  /** What the test under way has found. It replaces the report only once there is something to show. */
  const [fresh, setFresh] = useState<Results>({});
  const [finished, setFinished] = useState(0);
  const top = useRef<HTMLDivElement>(null);
  useEffect(() => top.current?.querySelector<HTMLElement>("[data-verdict]")?.focus({ preventScroll: true }), [finished]);
  const setup = pixelsPerMm && distance ? { pixelsPerMm, distance } : null;
  const stage = stages[at];
  const done = Object.keys(results).length > 0;

  function start(tests: TestName[]) {
    const before: Stage[] = setup ? [] : [{ name: "card" }, { name: "distance" }];
    setFresh(tests.length === ALL.length ? {} : results);
    setStages([...before, ...tests.flatMap((test) => STAGES[test])]);
    setAt(0);
  }

  function finish(found: Results) {
    const all = { ...fresh, ...found };
    setFresh(all);
    setAt(at + 1);
    if (at + 1 < stages.length) return;
    close(all);
    setFinished((times) => times + 1);
  }

  function close(found: Results) {
    setStages([]);
    if (found === results || Object.keys(found).length === 0) return;
    setResults(found);
    requestAnimationFrame(() => window.scrollTo(0, 0));
  }

  return (
    <div ref={top}>
      {done && setup ? (
        <Report
          results={results}
          setup={setup}
          onAgain={() => start(ALL)}
          onMove={() => {
            setDistance(null);
            setPixelsPerMm(null);
            setResults({});
          }}
        />
      ) : (
        <section className="relative h-[calc(100svh-4.1rem)] min-h-[34rem] overflow-hidden bg-pupil short:min-h-80 text-white">
          <LensChart rows={ROWS} place={PLACE} className="absolute inset-0" />
          <div className="pointer-events-none relative flex h-full max-w-md flex-col items-start justify-end gap-6 px-6 pb-10 sm:px-10 lg:pl-14 beside:max-w-[max(28vw,22rem)] beside:justify-center beside:pb-0">
            <h1 className="sr-only">Test your eyes</h1>
            <p className="text-xl leading-snug">
              Four tests in your browser: how sharply you see, how faint a shape you can make out, your color vision, and the center of
              your sight.
            </p>
            <button type="button" className="button pointer-events-auto bg-white text-limbus hover:bg-tear" onClick={() => start(ALL)}>
              Start the test
            </button>
            <p className="text-base text-white/80">You need a bank card for a moment, to measure your screen. Nothing leaves your browser.</p>
          </div>
        </section>
      )}
      <FourTests onPick={(test) => start([test])} />
      <Accuracy />
      {stage && (
        <Room stage={stage} share={at / stages.length} onLeave={() => close(fresh)}>
          <StageView
            key={at}
            stage={stage}
            setup={setup}
            pixelsPerMm={pixelsPerMm}
            onScreen={(found) => {
              setPixelsPerMm(found);
              setAt(at + 1);
            }}
            onDistance={(found) => {
              setDistance(found);
              setAt(at + 1);
            }}
            onDone={finish}
          />
        </Room>
      )}
    </div>
  );
}

const LIGHTS: Record<Stage["name"], string> = {
  card: "#eef2f3",
  distance: "#eef2f3",
  sharpness: "#fff",
  contrast: `rgb(${GRAY.code} ${GRAY.code} ${GRAY.code})`,
  color: "#000",
  grid: "#eef2f3",
};

/** The whole window, with nothing in it but the test. Its light changes with what is tested. */
function Room({ stage, share, onLeave, children }: { stage: Stage; share: number; onLeave: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  // Before the page is painted, and before the dialog is taken off it: only then does closing return the focus.
  useLayoutEffect(() => {
    const element = dialog.current;
    element?.showModal();
    // Opening a dialog focuses its first button, which here would be the way out.
    element?.querySelector<HTMLElement>("[data-main]")?.focus({ preventScroll: true });
    document.documentElement.style.overflow = "hidden";
    return () => {
      document.documentElement.style.overflow = "";
      element?.close();
    };
  }, []);

  return (
    <dialog
      ref={dialog}
      aria-label="Eye test"
      onCancel={(event) => {
        event.preventDefault();
        onLeave();
      }}
      className={`m-0 h-dvh max-h-none w-screen max-w-none overflow-y-auto transition-colors duration-700 ${stage.name === "color" ? "text-white" : "text-limbus"}`}
      style={{ backgroundColor: LIGHTS[stage.name] }}
    >
      <div className="flex min-h-full flex-col">
        <div className="flex items-center gap-6 px-4 py-3 sm:px-6">
          <div role="progressbar" aria-label="How far you are" aria-valuenow={Math.round(100 * share)} className="h-1.5 flex-1 bg-current/15">
            <div className="h-full bg-current transition-[width] duration-700" style={{ width: `${100 * share}%` }} />
          </div>
          <button type="button" onClick={onLeave} className="link shrink-0 py-1 text-base">
            Leave the test
          </button>
        </div>
        <div className="grid flex-1 place-items-center px-4 pt-2 pb-6 sm:px-8">{children}</div>
      </div>
    </dialog>
  );
}

interface StageViewProps {
  stage: Stage;
  setup: Setup | null;
  pixelsPerMm: number | null;
  onScreen: (pixelsPerMm: number) => void;
  onDistance: (millimeters: number) => void;
  onDone: (found: Results) => void;
}

function StageView({ stage, setup, pixelsPerMm, onScreen, onDistance, onDone }: StageViewProps) {
  const [briefed, setBriefed] = useState(false);
  const go = () => setBriefed(true);

  if (stage.name === "card") return <CardSize onDone={onScreen} />;
  if (stage.name === "distance") return pixelsPerMm && <Distance pixelsPerMm={pixelsPerMm} onDone={onDistance} />;
  if (!setup) return null;

  switch (stage.name) {
    case "sharpness":
      return briefed ? (
        <RingTest kind="sharpness" setup={setup} onDone={(found) => onDone(stage.eye === "right" ? { sharpRight: found } : { sharpLeft: found })} />
      ) : (
        <Brief title={`Cover your ${cover(stage.eye)} eye`} picture={<EyesPicture covered={cover(stage.eye)} />} onStart={go}>
          {stage.eye === "right" ? (
            <>
              <p>You’ll see rings with a gap. Tap the side the gap is on, or press that arrow key. For corners, press two arrows together.</p>
              <p>They get small fast. When you can’t tell, guess: right and wrong guesses are how the test finds your limit.</p>
              <p>Keep your glasses or lenses on if you use them for screens, and don’t lean in or squint.</p>
            </>
          ) : (
            <p>The same again with your left eye. Same seat, same distance.</p>
          )}
        </Brief>
      );
    case "contrast":
      return briefed ? (
        <RingTest kind="contrast" setup={setup} onDone={(contrast) => onDone({ contrast })} />
      ) : (
        <Brief title="Now both eyes" picture={<EyesPicture />} onStart={go}>
          <p>This time the rings stay large and fade instead. Say where the gap is, and guess when it’s gone.</p>
          <p>Turn your screen’s brightness up, and turn away from windows and lamps that reflect in it.</p>
        </Brief>
      );
    case "color":
      return briefed ? (
        <ColorTest setup={setup} onDone={(color) => onDone({ color })} />
      ) : (
        <Brief dark title="Find the colored ring" picture={<SamplePlate className="w-full max-w-sm" />} onStart={go}>
          <p>Some of the dots have a tint, and together they make a ring with one gap: right, top, left or bottom. This one opens at the top.</p>
          <p>Turn off night light and other filters that make your screen warmer, and take off tinted glasses.</p>
        </Brief>
      );
    case "grid":
      return briefed ? (
        <GridTest setup={setup} onDone={(found) => onDone(stage.eye === "right" ? { gridRight: found } : { gridLeft: found })} />
      ) : (
        <Brief title={`Cover your ${cover(stage.eye)} eye`} picture={<WarpedGrid className="w-full max-w-sm" />} onStart={go}>
          {stage.eye === "right" ? (
            <>
              <p>Next comes a grid with a dot in the middle. Look only at the dot, and notice the lines around it without looking at them.</p>
              <p>A healthy eye sees straight lines. With a swollen macula some bend, blur or vanish, as in this picture.</p>
            </>
          ) : (
            <p>The same again with your left eye. Look only at the dot.</p>
          )}
        </Brief>
      );
  }
}
