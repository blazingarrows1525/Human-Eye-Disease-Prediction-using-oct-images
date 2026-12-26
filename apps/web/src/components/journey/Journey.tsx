"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Pin } from "@/components/scan/Pin";
import { startScene } from "./startScene";
import { ease, onSlice, project, type Point, type View } from "./timeline";

/** The iris at 32 pixels, sent along with the page, so there is an eye to look at from the very first moment. */
const BLURRED_IRIS =
  "url(data:image/webp;base64,UklGRoYBAABXRUJQVlA4IHoBAABQCACdASogACAAPlEkj0WjoiEUBAA4BQSzAFYZQeanapwIMBtnZpprjL5nfgV+f+SErf9MuqLFLcnNpS2noLZLm/kX4k+ewPtuAAAA/v/xXWeq4xbFMC+/U3CfI+j8G0+4Vg8q+5LJrToDD7FtQrZT2VnHxE6Xf5fEeY7yCEfzgHH9saNK6UxDnpxFfKMbFC3byq62lsg9q5WjzO01iVv7VGcGDXh2vDrlpjsWT1N/8AAMitX3FvjWmuTyavXRxirqgqKazQuU2ZK5W1uDL5qSMov2JiKM7PRTpC1azL4ZDYhPHTRsTM//olL5grhxm5RZesJ5VWeUDmUMRs/c2eXhbRbmzsq7r2LyA/DKXiD8fCt7eQST7tphkXL4XuPXS1kOyHv5U9zo5778V+fMLR3ZuLLAhu7GzFg//J69zSotbco6Med5XM4GmdpeJu8Plj96MZ+sAS2gyU8cdVUhoj4rR9butrfN+LJOBJwirLVLhyiA9qkVQtPCQAA=)";

interface Beat {
  title: string;
  /** What to do. Left out of the version without motion, which has no light to move. */
  prompt?: string;
  body: string;
  /** Scroll progress at which the text starts to appear, is fully there, starts to leave, and is gone. */
  span: readonly [number, number, number, number];
  still: string;
  stillAlt: string;
}

const BEATS: Beat[] = [
  {
    title: "That gap is a window",
    body: "The pupil shuts down in bright light and opens in the dark. Anything a doctor sees of your retina, they see through it.",
    span: [0.1, 0.14, 0.19, 0.225],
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
  const hero = useRef<HTMLDivElement>(null);
  const beats = useRef<(HTMLDivElement | null)[]>([]);
  const labels = useRef<(HTMLDivElement | null)[]>([]);
  const [live, setLive] = useState(false);

  useEffect(() => setLive(supportsScene()), []);

  useEffect(() => {
    if (!live || !canvas.current) return;
    function progress() {
      const box = root.current?.getBoundingClientRect();
      if (!box) return 0;
      return Math.min(1, Math.max(0, -box.top / Math.max(1, box.height - window.innerHeight)));
    }
    function onFrame(view: View, aspect: number, light: readonly [number, number], p: number) {
      if (canvas.current) canvas.current.style.opacity = "1";
      show(hero.current, 1 - ease(0.03, 0.08, p));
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
  }, [live]);

  return (
    <section ref={root} className={`relative bg-pupil text-white ${live ? "h-[640vh]" : ""}`} aria-label="From the eye to the scan">
      <div className="sticky top-0 h-svh overflow-hidden [container-type:size]">
        <img
          src="/eye/iris-1024.webp"
          alt=""
          fetchPriority="high"
          className="absolute top-[32%] left-[56%] h-auto w-[130cqw] max-w-none -translate-x-1/2 -translate-y-1/2 lg:top-1/2 lg:left-[71%] lg:w-[104cqh] rounded-full bg-cover"
          width={1024}
          height={1024}
          style={{ backgroundImage: BLURRED_IRIS }}
        />
        {live && <canvas ref={canvas} aria-hidden="true" className="absolute inset-0 h-full w-full opacity-0 transition-opacity duration-700" />}

        <div
          ref={hero}
          className="absolute inset-x-0 bottom-0 bg-linear-to-t from-black from-55% to-transparent px-6 pt-32 pb-10 sm:px-10 lg:inset-y-0 lg:right-auto lg:flex lg:w-[46%] lg:flex-col lg:justify-center lg:bg-linear-to-r lg:from-black lg:from-35% lg:px-14 lg:pt-20 short:pt-16 short:pb-6 short:lg:pb-0"
        >
          <h1 className="chart-title">
            <span className="chart-row text-[length:min(26cqw,33cqh)] lg:text-[length:min(11.6cqw,26cqh)] short:text-[length:min(11.6cqw,21cqh)]">
              Look
            </span>
            <span className="chart-row text-[length:min(16.4cqw,20.8cqh)] [animation-delay:180ms] lg:text-[length:min(7.32cqw,16.4cqh)] short:text-[length:min(7.32cqw,13.2cqh)]">
              closer
            </span>
          </h1>
          <p className="mt-6 max-w-[34ch] text-xl leading-snug sm:text-2xl short:mt-3 short:max-w-[46ch] short:text-lg short:leading-snug">
            RetinaScope AI reads OCT scans of the retina for macular degeneration and diabetic swelling, and says so when it
            isn’t sure.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-3 short:mt-4 short:gap-y-1">
            <Link href="/studio" className="button bg-white text-limbus hover:bg-tear">
              Read a scan
            </Link>
            <p className={`text-white/75 ${live ? "" : "invisible"}`}>
              <span className="pointer-coarse:hidden">Your cursor is a light. Bring it near the pupil.</span>
              <span className="hidden pointer-coarse:inline">Tap the eye to move the light.</span>
            </p>
          </div>
        </div>

        {live &&
          BEATS.map((beat, i) => (
            <div
              key={beat.title}
              ref={(element) => {
                beats.current[i] = element;
              }}
              className="invisible absolute inset-x-0 bottom-0 bg-linear-to-t from-black/85 to-transparent px-6 pt-28 pb-10 opacity-0 sm:px-10 lg:px-14 lg:pb-14"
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
          {BEATS.slice(1, 3).map((beat) => (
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
