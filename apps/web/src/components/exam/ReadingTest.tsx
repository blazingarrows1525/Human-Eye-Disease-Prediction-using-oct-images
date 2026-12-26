"use client";

import { useEffect, useRef, useState } from "react";
import type { Look } from "@/lib/sight/focus";
import { letterHeight, PRINT, sentencesFor, summarize, wordsPerMinute, type Line, type ReadingAnswer } from "@/lib/sight/reading";
import type { Setup } from "@/lib/sight/screen";
import type { Eye } from "./tests";

/** Smaller letters than this turn into mush on any screen, in device pixels. */
const FEWEST_PIXELS = 7;

/** Letters crowd each other in a sentence, so they have to be this much larger than a ring on its own, in logMAR. */
const CROWDED = 0.1;

/** How tall a letter like x is in this font, as a share of the font's size. */
function measureX(element: HTMLElement): number {
  const pen = document.createElement("canvas").getContext("2d");
  if (!pen) return 0.5;
  pen.font = `100px ${getComputedStyle(element).fontFamily}`;
  return pen.measureText("x").actualBoundingBoxAscent / 100;
}

/** Sentences that get smaller. A question after each makes sure it was really read. */
export function ReadingTest({ eye, setup, onDone }: { eye: Eye; setup: Setup; onDone: (answer: ReadingAnswer | null, looks: Look[]) => void }) {
  const [sentences] = useState(() => sentencesFor(eye, Math.random));
  const [lines, setLines] = useState<Line[]>([]);
  const [step, setStep] = useState<"ready" | "reading" | "question">("ready");
  const [share, setShare] = useState<number | null>(null);
  const page = useRef<HTMLDivElement>(null);
  const began = useRef(0);
  const took = useRef(0);
  useEffect(() => setShare(page.current && measureX(page.current)), []);
  useEffect(() => page.current?.querySelector<HTMLElement>("[data-next]")?.focus({ preventScroll: true }), [step, lines.length]);

  const level = PRINT.largest - PRINT.step * lines.length;
  const sentence = sentences[lines.length];
  const pixels = letterHeight(level, setup.distance) * setup.pixelsPerMm;

  function next(read: boolean) {
    const all = [...lines, { level, speed: read ? wordsPerMinute(sentence.text, took.current) : 0, read }];
    const smaller = letterHeight(level - PRINT.step, setup.distance) * setup.pixelsPerMm;
    if (!read || smaller < FEWEST_PIXELS || level - PRINT.step < PRINT.smallest || all.length === sentences.length) {
      return onDone(summarize(all), all.map((line) => ({ distance: setup.distance, level: line.level - CROWDED, choices: sentence.choices.length, right: line.read })));
    }
    setLines(all);
    setStep("ready");
  }

  return (
    <div ref={page} className="grid w-full max-w-4xl justify-items-center gap-8 text-center">
      <div className="grid min-h-[46svh] w-full place-items-center">
        {step === "ready" && (
          <p className="max-w-[30ch] text-2xl">
            {lines.length ? "The next one is a bit smaller." : "Read each sentence out loud, as fast as you can without mistakes."}
          </p>
        )}
        {step === "reading" && share && (
          <p className="max-w-[24em] leading-snug" style={{ fontSize: pixels / share / (window.devicePixelRatio || 1) }}>
            {sentence.text}
          </p>
        )}
        {step === "question" && (
          <div>
            <p className="text-2xl">Which word was in it?</p>
            <div className="mt-6 flex flex-wrap justify-center gap-3">
              {sentence.choices.map((choice) => (
                <button key={choice} type="button" className="button bg-tear hover:brightness-94" onClick={() => next(choice === sentence.word)}>
                  {choice}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
      {step === "ready" && (
        <button
          type="button"
          data-next
          className="button bg-limbus text-white hover:bg-iris"
          onClick={() => {
            began.current = performance.now();
            setStep("reading");
          }}
        >
          Show the sentence
        </button>
      )}
      {step === "reading" && (
        <div className="flex flex-wrap justify-center gap-3">
          <button
            type="button"
            data-next
            className="button bg-limbus text-white hover:bg-iris"
            onClick={() => {
              took.current = performance.now() - began.current;
              setStep("question");
            }}
          >
            I’ve read it
          </button>
          <button type="button" className="button bg-tear hover:brightness-94" onClick={() => next(false)}>
            Too small to read
          </button>
        </div>
      )}
      {step === "question" && (
        <button type="button" className="link" onClick={() => next(false)}>
          I don’t know
        </button>
      )}
    </div>
  );
}
