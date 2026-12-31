"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Pin } from "@/components/scan/Pin";
import { startScene } from "./startScene";
import { ease, onSlice, project, type Point, type View } from "./timeline";

/** The opening scene has already shown the whole eye, so this one starts with the pupil filling the screen. */
const START = 0.185;

interface Beat {
  title: string;
  /** What to do. Left out of the version without motion, which has no light to move. */
  prompt?: ReactNode;
  body: string;
  /** Scroll progress at which the text starts to appear, is fully there, starts to leave, and is gone. */
  span: readonly [number, number, number, number];
  still: string;
  stillAlt: string;
}

const BEATS: Beat[] = [
  {
    title: "That gap is a window",
    prompt: (
      <>
        <span className="pointer-coarse:hidden">Your cursor is a light. Bring it near the pupil. </span>
        <span className="hidden pointer-coarse:inline">Tap the eye to move the light. </span>
      </>
    ),
    body: "The pupil shuts down in bright light and opens in the dark. Anything a doctor sees of your retina, they see through it.",
    span: [0.1, 0.14, 0.245, 0.28],
    still: "/eye/iris-1024.webp",
    stillAlt: "Close-up photograph of a green and gold human iris",
  },
  {
    title: "This is a retina",
    prompt: "Move the light to explore it. ",
    body: "The pale disc is where the optic nerve leaves the eye. The darker patch is the macula, and you are reading this sentence with yours.",
    span: [0.34, 0.39, 0.52, 0.56],
    still: "/eye/fundus.webp",
    stillAlt: "Photograph of a healthy retina with its blood vessels, optic disc and macula",
  },
  {
    title: "OCT lifts out a slice",
    body: "Near-infrared light bounces back from each layer at a slightly different moment, so the scanner can draw the retina from the side. Nothing touches the eye.",
    span: [0.63, 0.68, 0.76, 0.8],
    still: "/eye/slice.webp",
    stillAlt: "OCT scan of a healthy retina: thin, even layers with a dip in the middle",
  },
  {
    title: "A quarter of a millimeter, seen side-on",
    body: "This eye is healthy. Disease shows up as bumps, gaps and swelling in these lines, and that is what the model looks for.",
    span: [0.87, 0.91, 1.2, 1.3],
    still: "/eye/slice.webp",
    stillAlt: "OCT scan of a healthy retina: thin, even layers with a dip in the middle",
  },
];

interface Label {
  text: string;
  at: Point;
  side: "above" | "below";
  span: readonly [number, number, number, number];
  /** Only shows once the visitor's light is on it. */
  lit?: boolean;
}

const LABELS: Label[] = [
  { text: "Optic disc", at: [-0.66, 0.05, -0.06], side: "above", span: [0.36, 0.4, 0.51, 0.54], lit: true },
  { text: "Macula", at: [0.01, 0, -0.01], side: "above", span: [0.36, 0.4, 0.51, 0.54], lit: true },
  { text: "Fovea, your sharpest sight", at: onSlice(0.5, 0.25), side: "above", span: [0.88, 0.92, 1.2, 1.3] },
  { text: "RPE, the line drusen push up", at: onSlice(0.2, 0.342), side: "below", span: [0.9, 0.94, 1.2, 1.3] },
  { text: "Choroid, the blood supply", at: onSlice(0.8, 0.5), side: "below", span: [0.9, 0.94, 1.2, 1.3] },
];

function presence([a, b, c, d]: Beat["span"], p: number): number {
  return ease(a, b, p) * (1 - ease(c, d, p));
}

function show(element: HTMLElement | null, amount: number) {
  if (!element) return;
  element.style.opacity = amount.toFixed(3);
  element.style.visibility = amount > 0.01 ? "visible" : "hidden";
}

function supportsScene(): boolean {
  return (
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches &&
    Boolean(document.createElement("canvas").getContext("webgl2"))
  );
}

export function Journey() {
  const root = useRef<HTMLElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const beats = useRef<(HTMLDivElement | null)[]>([]);
  const labels = useRef<(HTMLDivElement | null)[]>([]);
  const [live, setLive] = useState(false);
  const [near, setNear] = useState(false);

  useEffect(() => setLive(supportsScene()), []);
  useEffect(() => {
    const coming = new IntersectionObserver(([entry]) => entry.isIntersecting && setNear(true), { rootMargin: "150% 0px" });
    if (root.current) coming.observe(root.current);
    return () => coming.disconnect();
  }, []);

  useEffect(() => {
    if (!live || !near || !canvas.current) return;
    function progress() {
      const box = root.current?.getBoundingClientRect();
      if (!box) return 0;
      return START + (1 - START) * Math.min(1, Math.max(0, -box.top / Math.max(1, box.height - window.innerHeight)));
    }
    function onFrame(view: View, aspect: number, light: readonly [number, number], p: number) {
      if (canvas.current) canvas.current.style.opacity = "1";
      BEATS.forEach((beat, i) => show(beats.current[i], presence(beat.span, p)));
      LABELS.forEach((label, i) => {
        const element = labels.current[i];
        const [x, y] = project(label.at, view, aspect);
        const distance = Math.hypot((2 * x - 1) * aspect - light[0], 1 - 2 * y - light[1]);
        show(element, presence(label.span, p) * (label.lit ? 1 - ease(0.25, 0.5, distance) : 1));
        element?.style.setProperty("--x", `${(x * 100).toFixed(2)}cqw`);
        element?.style.setProperty("--y", `${(y * 100).toFixed(2)}cqh`);
      });
    }
    return startScene({ canvas: canvas.current, progress, onFrame, onFail: () => setLive(false) });
  }, [live, near]);

  return (
    <section ref={root} className={`relative bg-pupil text-white ${live ? "h-[520vh]" : ""}`} aria-label="From the eye to the scan">
      <div className={`sticky top-0 overflow-hidden [container-type:size] ${live ? "h-svh" : "hidden"}`}>
        {live && <canvas ref={canvas} aria-hidden="true" className="absolute inset-0 h-full w-full opacity-0 transition-opacity duration-700" />}
        <div aria-hidden="true" className="absolute inset-x-0 top-0 h-28 bg-linear-to-b from-pupil to-transparent" />

        {live &&
          BEATS.map((beat, i) => (
            <div
              key={beat.title}
              ref={(element) => {
                beats.current[i] = element;
              }}
              className="invisible absolute inset-x-0 bottom-0 bg-linear-to-t from-pupil/85 to-transparent px-6 pt-28 pb-10 opacity-0 sm:px-10 lg:px-14 lg:pb-14"
            >
              <h2 className="max-w-[22ch] text-4xl leading-[1.05] font-bold tracking-tight text-balance sm:text-5xl">{beat.title}</h2>
              <p className="mt-4 max-w-[52ch] text-lg leading-relaxed text-white/90 sm:text-xl">
                {beat.prompt}
                {beat.body}
              </p>
              {i === BEATS.length - 1 && (
                <p className="mt-4 text-white/70">The iris, retina and scan are real pictures, from three different people.</p>
              )}
            </div>
          ))}

        {live &&
          LABELS.map((label, i) => (
            <div
              key={label.text}
              ref={(element) => {
                labels.current[i] = element;
              }}
              className="pointer-events-none invisible absolute top-0 left-0 [translate:var(--x)_var(--y)] opacity-0"
            >
              <Pin text={label.text} side={label.side} />
            </div>
          ))}
      </div>

      {!live && (
        <div className="mx-auto grid max-w-6xl gap-20 px-6 py-24 sm:px-10">
          {BEATS.slice(0, 3).map((beat) => (
            <div key={beat.title} className="grid items-center gap-8 lg:grid-cols-2">
              <img src={beat.still} alt={beat.stillAlt} className="w-full" />
              <div>
                <h2 className="text-4xl leading-[1.05] font-bold tracking-tight">{beat.title}</h2>
                <p className="mt-4 max-w-[52ch] text-lg leading-relaxed text-white/90">{beat.body}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
