"use client";

import { useEffect, useRef, useState } from "react";
import { isEmpty, merge, NOTHING, type Found, type Results } from "@/lib/sight/advice";
import { startFocus } from "@/lib/sight/focus";
import { Accuracy } from "./Accuracy";
import { LensChart } from "./LensChart";
import { Report } from "./Report";
import { Room } from "./Room";
import { StageView, type Looks } from "./StageView";
import { minutes, SHORT, stagesOf, type Eye, type Stage, type TestName } from "./tests";
import { TestMenu } from "./TestMenu";
import { useGauge } from "./useGauge";

const ROWS = [
  { text: "TEST", wide: 0.2, tall: 0.115 },
  { text: "YOUR EYES", wide: 0.115, tall: 0.062 },
  { text: "HOW SHARP HOW FAINT", wide: 0.055, tall: 0.026 },
  { text: "WHICH COLORS WHAT IS MISSING", wide: 0.034, tall: 0.0165 },
  { text: "YOU NEEDED THE LENS TO READ THIS LINE", wide: 0.02, tall: 0.0105 },
];
const PLACE = { wide: { x: 0.67, y: 0.5 }, tall: { x: 0.5, y: 0.31 } };

const NO_LOOKS: Looks = { right: [], left: [] };
/** From this line of the chart on, there is no blur left for a pinhole to take away. */
const SHARP = 0.1;

export function Exam() {
  const [stages, setStages] = useState<Stage[]>([]);
  const [at, setAt] = useState(0);
  const [asked, setAsked] = useState(false);
  const [pixelsPerMm, setPixelsPerMm] = useState<number | null>(null);
  const [distance, setDistance] = useState<number | null>(null);
  const [results, setResults] = useState<Results>(NOTHING);
  /** What the test under way has found. It replaces the report only once there is something to show. */
  const [fresh, setFresh] = useState<Results>(NOTHING);
  const [looks, setLooks] = useState<Looks>(NO_LOOKS);
  const [finished, setFinished] = useState(0);
  const gauge = useGauge();
  const top = useRef<HTMLDivElement>(null);
  useEffect(() => top.current?.querySelector<HTMLElement>("[data-verdict]")?.focus({ preventScroll: true }), [finished]);
  const setup = pixelsPerMm && distance ? { pixelsPerMm, distance } : null;
  const stage = stages[at];

  function start(tests: TestName[]) {
    const before: Stage[] = [];
    if (!asked) before.push({ name: "signs" });
    if (!setup) before.push({ name: "card" }, { name: "distance" });
    setFresh(results);
    setStages([...before, ...stagesOf(tests)]);
    setAt(0);
  }

  function finish(found: Found, answered: Partial<Looks> = {}) {
    const seen = { ...looks, ...answered };
    setLooks(seen);
    let all = merge(fresh, found);
    // Near and far rings together tell short sight from other blur, even before the paper comes out.
    if (stage.name === "far") {
      const judge = (eye: Eye) => ({ ...all[eye], focus: startFocus(seen[eye]).result() });
      all = { ...all, right: judge("right"), left: judge("left") };
    }
    setFresh(all);

    let next = at + 1;
    const needless = (stage?: Stage) => stage?.name === "pinhole" && (all[stage.eye].near?.value ?? 1) <= SHARP;
    while (needless(stages[next])) next++;
    setAt(next);
    if (next < stages.length) return;
    close(all);
    setFinished((times) => times + 1);
  }

  function close(found: Results) {
    gauge.end();
    setStages([]);
    if (found === results || isEmpty(found)) return;
    setResults(found);
    requestAnimationFrame(() => window.scrollTo(0, 0));
  }

  const note = { off: undefined, starting: "Starting the camera", on: "The camera watches your distance", failed: "No camera, so stay where you are" }[gauge.state];

  return (
    <div ref={top}>
      {!isEmpty(results) && setup ? (
        <Report
          results={results}
          setup={setup}
          onAgain={() => {
            setResults(NOTHING);
            setLooks(NO_LOOKS);
          }}
          onMove={() => {
            setDistance(null);
            setPixelsPerMm(null);
            setResults(NOTHING);
            setLooks(NO_LOOKS);
          }}
        />
      ) : (
        <section className="relative h-[calc(100svh-4.1rem)] min-h-[34rem] overflow-hidden bg-pupil short:min-h-80 text-white">
          <LensChart rows={ROWS} place={PLACE} className="absolute inset-0" />
          <div className="pointer-events-none relative flex h-full max-w-md flex-col items-start justify-end gap-6 px-6 pb-10 sm:px-10 lg:pl-14 beside:max-w-[max(28vw,22rem)] beside:justify-center beside:pb-0">
            <h1 className="sr-only">Test your eyes</h1>
            <p className="text-xl leading-snug">
              Twelve eye tests in your browser. Find out whether you need glasses, and whether something is wrong that glasses won’t fix.
            </p>
            <div className="pointer-events-auto flex flex-wrap gap-3">
              <button type="button" className="button bg-white text-limbus hover:bg-tear" onClick={() => start(SHORT)}>
                Take the {minutes(SHORT)}-minute check
              </button>
              <a href="#tests" className="button border-2 border-white/60 hover:bg-white/15">
                All twelve tests
              </a>
            </div>
            <p className="text-base text-white/80">Free, no account. You need a bank card for a moment, to measure your screen.</p>
          </div>
        </section>
      )}
      <TestMenu onPick={start} />
      <Accuracy />
      {stage && (
        <Room stage={stage} share={at / stages.length} note={note} onLeave={() => close(fresh)}>
          <StageView
            key={at}
            stage={stage}
            setup={setup}
            pixelsPerMm={pixelsPerMm}
            looks={looks}
            distanceNow={gauge.now}
            onSigns={() => {
              setAsked(true);
              setAt(at + 1);
            }}
            onScreen={(found) => {
              setPixelsPerMm(found);
              setAt(at + 1);
            }}
            onDistance={(found, watched) => {
              setDistance(found);
              if (watched) void gauge.begin(found);
              setAt(at + 1);
            }}
            onDone={finish}
            onLeave={() => close(fresh)}
          />
        </Room>
      )}
    </div>
  );
}
