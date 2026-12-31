"use client";

import { useEffect, useRef, useState } from "react";
import { startSight, type Sight as Strength } from "./startSight";

const SIGHTS: { name: string; text: string; strength: Strength }[] = [
  {
    name: "Healthy",
    text: "Sharp wherever you look. All of that detail comes from the fovea, a dip in the retina about 1.5 millimeters across.",
    strength: { bend: 0, smudge: 0, blur: 0 },
  },
  {
    name: "Early drusen",
    text: "Nothing has changed, and that is the problem. Early drusen rarely affect sight, so they turn up in scans long before anyone notices.",
    strength: { bend: 0, smudge: 0, blur: 0 },
  },
  {
    name: "Wet AMD",
    text: "Straight lines bend, and a smudge settles on whatever you look at. It can come on within days or weeks. Injections can often save sight if they start early.",
    strength: { bend: 1, smudge: 1, blur: 0.25 },
  },
  {
    name: "Diabetic swelling",
    text: "The middle blurs and colors look washed out. Leaking vessels have swollen the part of the retina you read with.",
    strength: { bend: 0.3, smudge: 0, blur: 1 },
  },
];

export function Sight() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [chosen, setChosen] = useState(2);
  const [ready, setReady] = useState(false);
  const strength = useRef(SIGHTS[chosen].strength);

  useEffect(() => {
    strength.current = SIGHTS[chosen].strength;
  }, [chosen]);

  useEffect(() => {
    if (!canvas.current) return;
    return startSight({
      canvas: canvas.current,
      sight: () => strength.current,
      wander: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      onReady: () => setReady(true),
    });
  }, []);

  return (
    <section aria-labelledby="sight-title">
      <div className="relative aspect-[4/3] w-full overflow-hidden bg-pupil sm:aspect-[16/9] sm:max-h-[82svh]">
        <img
          src="/eye/shopfront.webp"
          alt="A shop front in London with gold lettering, brickwork and tall windows"
          loading="lazy"
          className="absolute inset-0 h-full w-full object-cover"
        />
        <canvas
          ref={canvas}
          aria-hidden="true"
          className={`absolute inset-0 h-full w-full cursor-crosshair touch-pan-y transition-opacity duration-500 ${ready ? "" : "opacity-0"}`}
        />
      </div>
      <div className="grid gap-x-16 gap-y-8 px-6 py-14 sm:px-10 lg:grid-cols-[1fr_1.2fr] lg:px-14 lg:py-20">
        <div>
          <h2 id="sight-title" className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
            Now read the sign
          </h2>
          <p className="mt-4 max-w-[46ch] text-lg">
            Point at the picture. Where you point is where you’re looking, and these diseases damage exactly that spot.
          </p>
        </div>
        <div>
          <fieldset>
            <legend className="sr-only">Condition</legend>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {SIGHTS.map((sight, i) => (
                <label
                  key={sight.name}
                  className="button cursor-pointer bg-white/12 px-3 text-center hover:bg-white/25 has-checked:bg-white has-checked:text-limbus has-focus-visible:outline-3 has-focus-visible:outline-offset-3"
                >
                  <input type="radio" name="sight" className="sr-only" checked={i === chosen} onChange={() => setChosen(i)} />
                  {sight.name}
                </label>
              ))}
            </div>
          </fieldset>
          <p aria-live="polite" className="mt-6 min-h-[6em] max-w-[56ch] text-xl leading-snug sm:min-h-[4.5em]">
            {SIGHTS[chosen].text}
          </p>
          <p className="mt-3 text-base text-white/75">
            A simulation based on how patients describe it. Sight loss varies, and one good eye can hide it, so check each eye
            on its own.
          </p>
        </div>
      </div>
    </section>
  );
}
