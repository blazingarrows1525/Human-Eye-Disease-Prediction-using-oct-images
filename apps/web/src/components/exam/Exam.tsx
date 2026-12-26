"use client";

import { useEffect, useRef, useState } from "react";
import { isEmpty, merge, NOTHING, withoutFocus, type Found, type Results } from "@/lib/sight/advice";
import { startFocus, type Answer } from "@/lib/sight/focus";
import { Accuracy } from "./Accuracy";
import { LensChart } from "./LensChart";
import { diopters, isRough } from "./Powers";
import { Report } from "./Report";
import { Room } from "./Room";
import { StageView, type Answers } from "./StageView";
import { minutes, POWER, SHORT, showsPower, stagesOf, type Eye, type Stage, type TestName } from "./tests";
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

const NO_ANSWERS: Answers = { right: {}, left: {} };
/** From this line of the chart on, there is no blur left for a pinhole to take away. */
const SHARP = 0.1;

/** What the last test says about the power of this eye, and what all tests say together. */
function judge(answers: Answers[Eye], name: TestName) {
  // What a pinhole takes away is only known next to a look without it.
  const own = [...(name === "pinhole" ? (answers.sharpness ?? []) : []), ...(answers[name] ?? [])];
  const { glasses, low, high } = startFocus(own).result();
  return { powers: { [name]: { glasses, low, high } }, focus: startFocus(Object.values(answers).flat()).result() };
}

export function Exam() {
  const [stages, setStages] = useState<Stage[]>([]);
  const [at, setAt] = useState(0);
  /** The test that was on the screen last. */
  const [last, setLast] = useState<Stage["name"] | null>(null);
  const [asked, setAsked] = useState(false);
  const [worn, setWorn] = useState<boolean | null>(null);
  const [lens, setLens] = useState<number | null>(null);
  const [pixelsPerMm, setPixelsPerMm] = useState<number | null>(null);
  const [distance, setDistance] = useState<number | null>(null);
  const [results, setResults] = useState<Results>(NOTHING);
  /** What the test under way has found. It replaces the report only once there is something to show. */
  const [fresh, setFresh] = useState<Results>(NOTHING);
  const [answers, setAnswers] = useState<Answers>(NO_ANSWERS);
  const [finished, setFinished] = useState(0);
  const gauge = useGauge();
  const top = useRef<HTMLDivElement>(null);
  useEffect(() => top.current?.querySelector<HTMLElement>("[data-verdict]")?.focus({ preventScroll: true }), [finished]);
  const setup = pixelsPerMm && distance ? { pixelsPerMm, distance } : null;
  const stage = stages[at];

  function start(tests: TestName[]) {
    const before: Stage[] = [];
    if (!asked) before.push({ name: "signs" });
    if (tests.some(showsPower)) before.push({ name: "wear" });
    if (!setup) before.push({ name: "card" }, { name: "distance" });
    setFresh(results);
    setLast(null);
    setStages([...before, ...stagesOf(tests)]);
    setAt(0);
  }

  function finish(found: Found, answered: Partial<Record<Eye, Answer[]>> = {}, lensNow = lens) {
    const seen = { ...answers };
    let all = merge(fresh, { ...found, ...(worn !== null && { worn }) });
    for (const eye of ["right", "left"] as const) {
      const mine = answered[eye];
      if (!mine?.length) continue;
      const name = stage.name as TestName;
      seen[eye] = { ...seen[eye], [name]: mine };
      all = merge(all, { [eye]: judge(seen[eye], name) });
    }
    setAnswers(seen);
    setFresh(all);
    setLast(stage.name);

    let next = at + 1;
    const needless = (stage?: Stage) =>
      (stage?.name === "pinhole" && (all[stage.eye].near?.value ?? 1) <= SHARP) || (stage?.name === "lens" && stage.eye === "left" && lensNow === 0);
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

  function forget() {
    setResults(NOTHING);
    setAnswers(NO_ANSWERS);
    setWorn(null);
    setLens(null);
  }

  const soFar = (["right", "left"] as const)
    .flatMap((eye) => {
      const power = fresh[eye].focus;
      return power && !isRough(power) ? `${eye === "right" ? "Right" : "Left"} ${diopters(power.glasses)}` : [];
    })
    .join(", ");

  const note = { off: undefined, starting: "Starting the camera", on: "The camera watches your distance", failed: "No camera, so stay where you are" }[gauge.state];

  return (
    <div ref={top}>
      {!isEmpty(results) && setup ? (
        <Report
          results={results}
          setup={setup}
          onAgain={forget}
          onMove={() => {
            setDistance(null);
            setPixelsPerMm(null);
            forget();
          }}
        />
      ) : (
        <section className="relative h-[calc(100svh-4.1rem)] min-h-[34rem] overflow-hidden bg-pupil short:min-h-80 text-white">
          <LensChart rows={ROWS} place={PLACE} className="absolute inset-0" />
          <div className="pointer-events-none relative flex h-full max-w-md flex-col items-start justify-end gap-6 px-6 pb-10 sm:px-10 lg:pl-14 beside:max-w-[max(28vw,22rem)] beside:justify-center beside:pb-0">
            <h1 className="sr-only">Test your eyes</h1>
            <p className="text-xl leading-snug">
              Find the power of each eye in diopters, like −1.50. And find out whether something is wrong that glasses won’t fix.
            </p>
            <div className="pointer-events-auto flex flex-wrap gap-3">
              <button type="button" className="button bg-white text-limbus hover:bg-tear" onClick={() => start(POWER)}>
                Find my power, {minutes(POWER)} minutes
              </button>
              <button type="button" className="button border-2 border-white/60 hover:bg-white/15" onClick={() => start(SHORT)}>
                Quick eye check, {minutes(SHORT)} minutes
              </button>
              <a href="#tests" className="link self-center">
                See all fifteen tests
              </a>
            </div>
            <p className="text-base text-white/80">Free, no account. Have a bank card, some paper and, if you can, a pair of reading glasses at hand.</p>
          </div>
        </section>
      )}
      <TestMenu onPick={start} />
      <Accuracy />
      {stage && (
        <Room stage={stage} share={at / stages.length} note={note} soFar={soFar} onLeave={() => close(fresh)}>
          <StageView
            key={at}
            stage={stage}
            first={last !== stage.name}
            setup={setup}
            pixelsPerMm={pixelsPerMm}
            answers={answers}
            worn={worn}
            lens={lens}
            distanceNow={gauge.now}
            onSigns={() => {
              setAsked(true);
              setAt(at + 1);
            }}
            onWear={(now) => {
              // Powers on top of glasses and powers without them don't mix.
              if (worn !== null && now !== worn) {
                setAnswers(NO_ANSWERS);
                setFresh(withoutFocus(fresh));
              }
              setWorn(now);
              setAt(at + 1);
            }}
            onLens={(power) => {
              setLens(power);
              if (!power && stage.name === "lens") finish({}, {}, power);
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
