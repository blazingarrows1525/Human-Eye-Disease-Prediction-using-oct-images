"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ScanPins } from "@/components/scan/Pin";
import { ScanView } from "@/components/scan/ScanView";
import { CLASS_NAMES, inSentence, percent } from "@/lib/content";
import { SPOT_IT, type SiteScan } from "@/lib/scans";

const isSick = (scan: SiteScan) => scan.truth !== "NORMAL";
const modelWasRight = (scan: SiteScan) => !scan.answer.unsure && scan.answer.code === scan.truth;

function modelSaid({ answer }: SiteScan): string {
  const name = inSentence(CLASS_NAMES[answer.code]);
  return answer.unsure
    ? `The model wasn’t sure. Its best guess was ${name}, at ${percent(answer.confidence)}.`
    : `The model said ${name} and was ${percent(answer.confidence)} sure.`;
}

/** Six held-out scans, one question each. The answers and heat maps are the model's own, recorded by ml/site_scans.py. */
export function SpotIt() {
  const [turn, setTurn] = useState(0);
  /** One entry per answered scan: did the visitor think something was wrong? */
  const [guesses, setGuesses] = useState<boolean[]>([]);
  const [heat, setHeat] = useState(false);
  const onward = useRef<HTMLButtonElement>(null);
  const answered = guesses.length > turn;
  const scan = SPOT_IT[turn];

  // The two answer buttons disappear once used, so keyboard focus needs somewhere to go.
  useEffect(() => {
    if (answered) onward.current?.focus({ preventScroll: true });
  }, [answered]);

  function next() {
    setHeat(false);
    setTurn(turn + 1);
  }

  function restart() {
    setGuesses([]);
    setTurn(0);
  }

  return (
    <section aria-labelledby="spot-title" className="bg-pupil px-6 py-24 text-white sm:px-10 lg:px-14 lg:py-32">
      <div className="mx-auto max-w-6xl">
        <h2 id="spot-title" className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
          Can you spot it?
        </h2>
        <p className="mt-4 max-w-[54ch] text-lg text-white/90">
          Six real scans from six people. Is the eye healthy, or is something wrong? Hold your cursor or finger on a scan to
          magnify it.
        </p>

        {scan ? (
          <>
            <ScanView
              key={scan.id}
              src={scan.view}
              alt={answered ? `${scan.alt}. ${scan.note}` : scan.alt}
              aspect={scan.width / scan.height}
              heat={answered ? scan.heat : null}
              heatAmount={heat ? 1 : 0}
              className="mx-auto mt-16 sm:mt-10 [--scan-height:56svh]"
            >
              {answered && !heat && <ScanPins pins={scan.pins} />}
            </ScanView>
            <div className="mt-8 grid min-h-60 content-start gap-6 lg:grid-cols-[1fr_auto]">
              <div aria-live="polite">
                {answered ? (
                  <>
                    <p className="text-3xl leading-tight font-bold tracking-tight">
                      {guesses[turn] === isSick(scan) ? "Yes. " : "No. "}
                      {isSick(scan) ? `This is ${inSentence(scan.name)}.` : "This eye is healthy."}
                    </p>
                    <p className="mt-3 max-w-[58ch] text-lg">{scan.note}</p>
                    <p className="mt-2 max-w-[58ch] text-lg text-white/80">{modelSaid(scan)}</p>
                  </>
                ) : (
                  <p className="text-xl text-white/80">
                    Scan {turn + 1} of {SPOT_IT.length}
                  </p>
                )}
              </div>
              <div className="flex flex-wrap content-start items-start gap-3">
                {answered ? (
                  <>
                    <button type="button" aria-pressed={heat} onClick={() => setHeat(!heat)} className="button bg-white/15 hover:bg-white/25">
                      {heat ? "Hide the heat map" : "Where did the model look?"}
                    </button>
                    <button ref={onward} type="button" onClick={next} className="button bg-white text-limbus hover:bg-tear">
                      {turn + 1 < SPOT_IT.length ? "Next scan" : "See how you did"}
                    </button>
                  </>
                ) : (
                  [
                    { label: "Healthy", sick: false },
                    { label: "Something’s wrong", sick: true },
                  ].map((choice) => (
                    <button
                      key={choice.label}
                      type="button"
                      onClick={() => setGuesses([...guesses, choice.sick])}
                      className="button bg-white text-limbus hover:bg-tear"
                    >
                      {choice.label}
                    </button>
                  ))
                )}
              </div>
            </div>
          </>
        ) : (
          <Tally guesses={guesses} onRestart={restart} />
        )}
      </div>
    </section>
  );
}

function Tally({ guesses, onRestart }: { guesses: boolean[]; onRestart: () => void }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus({ preventScroll: true }), []);
  const yours = SPOT_IT.filter((scan, i) => guesses[i] === isSick(scan)).length;
  const right = SPOT_IT.filter(modelWasRight).length;
  const unsure = SPOT_IT.filter((scan) => scan.answer.unsure).length;

  return (
    <div className="mt-10">
      <h3 ref={heading} tabIndex={-1} className="text-3xl leading-tight font-bold tracking-tight outline-none">
        You got {yours} of {SPOT_IT.length}
      </h3>
      <p className="mt-3 max-w-[58ch] text-lg">
        The model got {right}
        {unsure > 0 && ` and said it wasn’t sure about ${unsure === 1 ? "the other one" : `${unsure} more`}`}. Unlike you, it has seen
        30,000 scans before these.
      </p>
      <ul className="mt-8 grid grid-cols-2 gap-x-5 gap-y-8 lg:grid-cols-3">
        {SPOT_IT.map((scan, i) => (
          <li key={scan.id}>
            <img src={scan.view} alt="" loading="lazy" className="aspect-[2.3] w-full object-cover" />
            <p className="mt-2 font-bold">{scan.name}</p>
            <p className="text-white/80">
              You were {guesses[i] === isSick(scan) ? "right" : "wrong"}. The model was{" "}
              {scan.answer.unsure ? "not sure" : modelWasRight(scan) ? "right" : "wrong"}.
            </p>
          </li>
        ))}
      </ul>
      <div className="mt-10 flex flex-wrap gap-3">
        <Link href="/atlas" className="button bg-white text-limbus hover:bg-tear">
          Learn what to look for
        </Link>
        <button type="button" onClick={onRestart} className="button bg-white/15 hover:bg-white/25">
          Play again
        </button>
      </div>
    </div>
  );
}
