"use client";

import { useEffect, useRef, useState } from "react";
import { LAYERS, TALLER } from "./layers";
import { startRetina, type Sickness, type View } from "./startRetina";

const STATES: { sickness: Sickness | null; name: string; text: string }[] = [
  {
    sickness: null,
    name: "Healthy",
    text: "Light passes through the upper layers to reach the light-sensing cells. The dip is the center of your sight, where those layers move aside.",
  },
  { sickness: "drusen", name: "Drusen", text: "Fatty deposits build up under the pigment layer and push it into bumps." },
  {
    sickness: "wet",
    name: "Wet AMD",
    text: "New blood vessels grow up from below and leak. Fluid lifts the light-sensing cells off the pigment layer that feeds them.",
  },
  {
    sickness: "swollen",
    name: "Diabetic swelling",
    text: "Damaged vessels leak into the retina. Fluid gathers in pockets, the layers swell and the dip fills in.",
  },
];

/** A block of retina in 3D that shows what each disease does to it, and comes apart into its layers. */
export function RetinaBlock() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<(HTMLLIElement | null)[]>([]);
  const [at, setAt] = useState(0);
  const [apart, setApart] = useState(0);
  const [state, setState] = useState<"waiting" | "ready" | "failed">("waiting");
  const view = useRef<View>({ sickness: null, apart: 0 });
  view.current = { sickness: STATES[at].sickness, apart };

  useEffect(() => {
    if (!canvas.current) return;
    return startRetina({
      canvas: canvas.current,
      labels: labels.current.filter((label) => label !== null),
      view: () => view.current,
      sway: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      onReady: () => setState("ready"),
      onFail: () => setState("failed"),
    });
  }, []);

  if (state === "failed") return null;
  return (
    <section aria-labelledby="block-title" className="relative overflow-hidden bg-pupil text-white">
      <div className="relative h-[62svh] min-h-96 lg:h-[70svh]">
        <canvas
          ref={canvas}
          role="img"
          aria-label={`A block of retina in 3D. ${STATES[at].name}: ${STATES[at].text}`}
          className={`h-full w-full cursor-grab touch-pan-y transition-opacity duration-700 active:cursor-grabbing ${state === "ready" ? "" : "opacity-0"}`}
        />
        <ul aria-label="Layers, from the inside of the eye outward" className="pointer-events-none absolute inset-0">
          {LAYERS.map((layer, index) => (
            <li
              key={layer.name}
              ref={(element) => {
                labels.current[index] = element;
              }}
              className="absolute top-0 left-0 text-sm leading-none whitespace-nowrap opacity-0 sm:text-base"
            >
              <span className="block -translate-y-1/2 pl-3">{layer.name}</span>
            </li>
          ))}
        </ul>
      </div>
      <div className="grid gap-x-16 gap-y-8 px-6 pb-12 sm:px-10 lg:grid-cols-[1fr_auto] lg:items-end lg:px-14">
        <div>
          <h2 id="block-title" className="text-3xl font-bold tracking-tight">
            What goes wrong inside
          </h2>
          <fieldset className="mt-5">
            <legend className="sr-only">Condition</legend>
            <div className="flex flex-wrap gap-2">
              {STATES.map((option, index) => (
                <label
                  key={option.name}
                  className="cursor-pointer rounded-sm border border-white/45 px-4 py-2 font-bold hover:border-white has-checked:border-white has-checked:bg-white has-checked:text-limbus has-focus-visible:outline-3 has-focus-visible:outline-offset-3 has-focus-visible:outline-white"
                >
                  <input type="radio" name="condition" className="sr-only" checked={at === index} onChange={() => setAt(index)} />
                  {option.name}
                </label>
              ))}
            </div>
          </fieldset>
          <p aria-live="polite" className="mt-5 min-h-[4.2em] max-w-[52ch] text-lg leading-snug lg:min-h-[2.8em]">
            {STATES[at].text}
          </p>
        </div>
        <div className="lg:w-80">
          <label htmlFor="apart" className="font-bold">
            Pull the layers apart
          </label>
          <input
            id="apart"
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={apart}
            onChange={(event) => setApart(Number(event.target.value))}
            className="mt-3 block w-full accent-white"
          />
          <p className="mt-4 text-sm text-white/75">
            A drawing, not a scan. The layers have their real thicknesses, but the block is {TALLER} times taller than life and the
            cells are larger. Drag it to turn it.
          </p>
        </div>
      </div>
    </section>
  );
}
