"use client";

import { useState } from "react";
import { fromPaper, PAPER, type Paper } from "@/lib/sight/focus";
import { other, type Eye } from "./tests";

/** What to hold up, from the shortest to the longest. */
const LENGTHS = [
  { title: "half a sheet of paper away", how: "Fold a sheet across the middle and hold its shorter side" },
  { title: "one short side away", how: "Hold the short side of a sheet of paper" },
  { title: "one long side away", how: "Hold the long side of a sheet of paper" },
  { title: "two short sides away", how: "Hold the short sides of two sheets, end to end" },
  { title: "two long sides away", how: "Hold the long sides of two sheets, end to end" },
  { title: "three long sides away", how: "Hold the long sides of three sheets, end to end" },
];
/** Countries that print on US letter paper. */
const LETTER = /-(US|CA|MX|PH|CL|CO)$/;
/** Nobody can hold a phone farther away than their arm is long. */
const IN_HAND = 5;

let chosen: Paper | null = null;

/** The distances somebody can measure with a sheet of paper, from eye to screen. */
export function usePaper() {
  const [paper, setPaper] = useState<Paper>(() => chosen ?? (LETTER.test(navigator.language) ? "letter" : "a4"));
  const distances = fromPaper(paper).slice(0, window.innerWidth < 700 ? IN_HAND : undefined);
  return {
    paper,
    distances,
    swap() {
      chosen = paper === "a4" ? "letter" : "a4";
      setPaper(chosen);
    },
  };
}
export type PaperRuler = ReturnType<typeof usePaper>;

/** Rounded for people who would rather use a tape measure. */
const inCentimeters = (distance: number) => Math.round((distance - 12) / 10);

/** Shown all the time, because a look with the wrong eye or from the wrong place spoils the result without a trace. */
export const reminder = (eye: Eye, distance: number) => `${eye === "right" ? "Right" : "Left"} eye only, ${inCentimeters(distance)} centimeters away.`;

interface PaperStepProps {
  ruler: PaperRuler;
  /** Which of the ruler's distances. */
  place: number;
  first: boolean;
  /** The eye that looks. */
  eye: Eye;
  onReady: () => void;
}

/** Where to sit next, measured with a sheet of paper. */
export function PaperStep({ ruler, place, first, eye, onReady }: PaperStepProps) {
  const { title, how } = LENGTHS[place];
  return (
    <div className="grid w-full max-w-5xl items-center gap-x-16 gap-y-8 text-limbus beside:grid-cols-2">
      <PaperPicture place={place} />
      <div>
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
          {first ? "Sit" : "Now sit"} {title}
        </h2>
        <div className="mt-5 grid max-w-[46ch] gap-3 text-lg">
          <p>
            {how}, from the screen to the bridge of your nose. That is <strong>{inCentimeters(ruler.distances[place])} centimeters</strong>, if you have a
            tape measure. Then put the paper down, <strong>cover your {other(eye)} eye</strong> and stay there.
          </p>
          <p>If things are blurry from there, that’s fine. Guess, and don’t move closer.</p>
        </div>
        <button key={place} type="button" autoFocus data-main onClick={onReady} className="button mt-7 bg-limbus text-white hover:bg-iris">
          I’m there
        </button>
        {first && (
          <p className="mt-6 text-base">
            Your paper is {ruler.paper === "a4" ? "A4" : "US letter"}, right?{" "}
            <button type="button" className="link" onClick={ruler.swap}>
              No, it’s {ruler.paper === "a4" ? "US letter" : "A4"}
            </button>
          </p>
        )}
      </div>
    </div>
  );
}

/** An eye, sheets of paper and a screen from the side. */
function PaperPicture({ place }: { place: number }) {
  const length = [84, 112, 150, 200, 268, 360][place];
  const count = [1, 1, 1, 2, 2, 3][place];
  const sheet = length / count;
  const bridge = 392;
  return (
    <svg viewBox="0 0 490 300" role="img" aria-label={`Paper reaches from the screen to the bridge of the nose: ${LENGTHS[place].title}.`} className="w-full max-w-lg">
      <path d={`M${bridge - length - 7} 26V206`} stroke="#10252c" strokeWidth="14" />
      {Array.from({ length: count }, (_, i) => (
        <rect key={i} x={bridge - length + i * sheet + 1} y="116" width={sheet - 2} height={sheet * (place % 2 ? 1.41 : 0.71)} fill="#dbe4e7" stroke="#38625f" strokeWidth="2" />
      ))}
      <path d={`M${bridge - length} 100H${bridge}M${bridge - length} 91v18M${bridge} 91v18`} stroke="#a8201a" strokeWidth="4" />
      <circle cx={bridge + 50} cy="80" r="40" fill="#fff" stroke="#10252c" strokeWidth="5" />
      <path d={`M${bridge + 14} 62a28 26 0 0 0 0 37`} fill="#dbe4e7" stroke="#10252c" strokeWidth="3" />
      <path d={`M${bridge + 22} 60v12M${bridge + 22} 88v12`} stroke="#38625f" strokeWidth="6" />
    </svg>
  );
}

/** Follows small moves away from a known distance, if the camera is on. */
export function startDrift(now: () => number | null) {
  let from: number | null = null;
  return {
    hold: () => void (from = now()),
    /** How far away they really are, when they started out this far away. */
    correct(distance: number): number {
      const at = now();
      return from && at ? (distance * at) / from : distance;
    },
  };
}
