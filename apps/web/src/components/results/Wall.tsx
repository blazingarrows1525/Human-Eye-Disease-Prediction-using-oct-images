"use client";

import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import wall from "@/data/wall.json";
import { CLASS_NAMES, inSentence } from "@/lib/content";
import { ANSWERS, findingName } from "@/lib/results";

const GROUPS = wall.groups as [string, number][];
const SCANS = wall.said.length;
const ROWS = Math.ceil(SCANS / wall.columns);
const NAMED = SCANS - wall.findings.length;
const UNSURE = ANSWERS.length;
const LENS = 288;

/** What each scan is marked against: an answer’s index, -1 for a disease the model has no name for, null for an unclear label. */
const TRUTHS = GROUPS.flatMap(([code, count]) => Array<number | null>(count).fill(code === "UNCLEAR" ? null : ANSWERS.indexOf(code)));
const said = (i: number) => Number(wall.said[i]);
const isUnclear = (i: number) => said(i) !== UNSURE && TRUTHS[i] === null;
const isWrong = (i: number) => said(i) !== UNSURE && TRUTHS[i] !== null && said(i) !== TRUTHS[i];
const every = Array.from({ length: SCANS }, (_, i) => i);
const wrongTotal = every.filter(isWrong).length;
const unclearTotal = every.filter(isUnclear).length;
const unsureTotal = every.filter((i) => said(i) === UNSURE).length;
const whole = (n: number) => n.toLocaleString("en-US");

interface Spot {
  scan: number;
  /** The tile, in pixels from the figure's top left corner. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** How far left the lens may sit without leaving the page. */
  room: number;
}

/** Every unseen scan we may show, as one picture. A lens names the one under the pointer. */
export function Wall() {
  const figure = useRef<HTMLElement>(null);
  const picture = useRef<HTMLImageElement>(null);
  const [spot, setSpot] = useState<Spot | null>(null);

  function look(scan: number) {
    if (!figure.current || !picture.current || scan < 0 || scan >= SCANS) return;
    const page = figure.current.getBoundingClientRect();
    const box = picture.current.getBoundingClientRect();
    const [width, height] = [box.width / wall.columns, box.height / ROWS];
    setSpot({
      scan,
      x: box.left - page.left + (scan % wall.columns) * width,
      y: box.top - page.top + Math.floor(scan / wall.columns) * height,
      width,
      height,
      room: page.width - LENS - 12,
    });
  }

  function point(event: PointerEvent<HTMLImageElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const column = Math.floor(((event.clientX - box.left) / box.width) * wall.columns);
    const row = Math.floor(((event.clientY - box.top) / box.height) * ROWS);
    look(row * wall.columns + column);
  }

  function step(event: KeyboardEvent) {
    const move = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: wall.columns, ArrowUp: -wall.columns }[event.key];
    if (event.key === "Escape") setSpot(null);
    if (!move) return;
    event.preventDefault();
    look((spot?.scan ?? -1) + move);
  }

  const above = spot !== null && spot.y > ROWS * spot.height * 0.45;
  return (
    <figure ref={figure} className="relative bg-pupil text-white">
      <div
        role="group"
        aria-label="Wall of scans. The arrow keys move the lens from scan to scan."
        tabIndex={0}
        onKeyDown={step}
        onBlur={() => setSpot(null)}
        onScroll={() => setSpot(null)}
        className="overflow-x-auto overflow-y-hidden -outline-offset-3"
      >
        <img
          ref={picture}
          src="/scans/wall.webp"
          alt={`${whole(SCANS)} OCT scans as small tiles. ${wrongTotal} are red, where the model was wrong, and ${unsureTotal} are dim, where it was not sure.`}
          width={wall.columns * 32}
          height={ROWS * 16}
          onPointerMove={point}
          onPointerDown={point}
          onPointerLeave={(event) => event.pointerType === "mouse" && setSpot(null)}
          className="wall-rise h-auto w-full min-w-[80rem] cursor-crosshair"
        />
      </div>
      {spot && (
        <>
          <span
            aria-hidden="true"
            className="pointer-events-none absolute outline-2 outline-white"
            style={{ left: spot.x, top: spot.y, width: spot.width, height: spot.height }}
          />
          <div
            className="pointer-events-none absolute z-10 bg-pupil shadow-[0_0_0_2px_#fff,0_18px_50px_rgb(0_0_0/0.7)]"
            style={{
              width: LENS,
              left: Math.min(Math.max(12, spot.x + spot.width / 2 - LENS / 2), spot.room),
              top: above ? spot.y - 10 : spot.y + spot.height + 10,
              transform: above ? "translateY(-100%)" : undefined,
            }}
          >
            <Lens scan={spot.scan} />
          </div>
        </>
      )}
      <figcaption className="grid gap-x-16 gap-y-4 px-6 pt-6 pb-10 sm:px-10 lg:grid-cols-2 lg:px-14">
        <ul className="flex flex-wrap gap-x-6 gap-y-2">
          <Key className="bg-[#8f9ea2]" label={`${whole(SCANS - wrongTotal - unsureTotal - unclearTotal)} right`} />
          <Key className="bg-[#2f3739]" label={`${whole(unsureTotal)} not sure`} />
          <Key className="bg-[#e0382c]" label={`${whole(wrongTotal)} wrong`} />
          <Key className="bg-[#5fa3ab]" label={`${whole(unclearTotal)} can’t be marked`} />
        </ul>
        <p className="max-w-[56ch] text-white/75">
          Healthy eyes come first, then drusen, diabetic swelling, wet AMD, diseases it can’t name, and scans labeled only
          “suspected wet AMD”, which nobody can mark. The Zeiss scans are missing, because their license doesn’t clearly allow
          showing them.
        </p>
      </figcaption>
    </figure>
  );
}

function Key({ className, label }: { className: string; label: string }) {
  return (
    <li className="flex items-center gap-2">
      <span aria-hidden="true" className={`h-3 w-5 outline-1 outline-white/40 ${className}`} />
      {label}
    </li>
  );
}

const strips: HTMLImageElement[] = [];

/** Sharp copies of the scans come in strips, each fetched once somebody looks at one of its rows. */
function stripOf(row: number): HTMLImageElement {
  const i = Math.floor(row / wall.strip);
  if (!strips[i]) {
    strips[i] = new Image();
    strips[i].src = `/scans/wall-${i}.webp`;
  }
  return strips[i];
}

function Lens({ scan }: { scan: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const row = Math.floor(scan / wall.columns);
    const strip = stripOf(row);
    function draw() {
      const ink = canvas.current?.getContext("2d");
      if (!ink) return;
      const width = strip.naturalWidth / wall.columns;
      ink.imageSmoothingQuality = "high";
      ink.drawImage(strip, (scan % wall.columns) * width, ((row % wall.strip) * width) / 2, width, width / 2, 0, 0, 2 * LENS, LENS);
    }
    if (strip.complete) draw();
    else {
      canvas.current?.getContext("2d")?.clearRect(0, 0, 2 * LENS, LENS);
      strip.addEventListener("load", draw);
    }
    return () => strip.removeEventListener("load", draw);
  }, [scan]);

  const label = scan < NAMED ? CLASS_NAMES[ANSWERS[TRUTHS[scan] as number]] : findingName(wall.findings[scan - NAMED]);
  const answer = said(scan);
  return (
    <>
      <canvas ref={canvas} width={LENS * 2} height={LENS} className="block w-full" />
      <p className="px-3 pt-2 pb-3 text-base leading-snug" aria-live="polite">
        <span className="block font-bold">Labeled {inSentence(label)}</span>
        {answer === UNSURE ? (
          "The model wasn’t sure."
        ) : (
          <>
            The model said {inSentence(CLASS_NAMES[ANSWERS[answer]])}, {wall.sure.slice(2 * scan, 2 * scan + 2)}% sure.
            {isWrong(scan) && <strong className="text-[#ff8a80]"> Wrong.</strong>}
          </>
        )}
      </p>
    </>
  );
}
