"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { NAMES, PARTS, row, type Axis, type Part } from "./anatomy";
import { axisOf, canPin, closeUp, edges, IRIS, isWide, LENGTH, nameAt, openView, poseAt, type Layout } from "./camera";
import { Layers, mm, Names, shift } from "./Layers";
import { ONE_LINE, TWO_LINES } from "./letters";
import { loadTurn, type Turn } from "./turn";

/** Said again further down, where the scan is explained. */
const LINE = "Nothing touches the eye.";
const ORIGIN = "The iris and retina are photos of two people. The rest is a 3D model in real proportions.";
/** The iris is laid out this much larger than it first appears, so that it stays sharp when the camera comes close. */
const SPARE = 2;

/** Real scans and a real retina, out of focus right in front of the camera. The closer, the larger, blurrier and faster. */
const NEAR = [
  { src: "near-scan", width: 1102, height: 846, depth: 1, side: -1, place: "left-[calc(-54cqh-2rem)] top-[20%] w-[104cqh] upright:-left-[48cqw] upright:top-auto upright:bottom-[-3%] upright:w-[min(66cqw,100cqh)]" },
  { src: "near-retina", width: 680, height: 680, depth: 0.72, side: 1, place: "right-[calc(-15cqh-3rem)] top-[4%] w-[46cqh] upright:-right-[25cqw] upright:top-[calc(3%+1.75rem)] upright:w-[34cqw]" },
  { src: "near-slide", width: 788, height: 472, depth: 0.5, side: 1, place: "right-[calc(-22cqh-3rem)] bottom-[1%] w-[64cqh] upright:hidden" },
] as const;

/** How far things follow the mouse, in pixels, and how slowly. */
const SWAY = { near: 30, eye: 7, name: 3, wall: 2 };
const SLOW = 5;

const show = (element: HTMLElement | null, amount: number) => {
  if (!element) return;
  element.style.opacity = amount.toFixed(3);
  element.style.visibility = amount > 0.004 ? "visible" : "hidden";
};

/** Too faint to see, but painted. Large pictures that first had to be painted when they are needed would make the scroll stutter. */
const FAINT = 0.004;
/** The parts get painted one after another, well before the eye opens, from whichever side one scrolls in. */
const isAwake = (t: number, i: number) => t > 1.1 + 0.04 * i && t < 4.65 - 0.04 * i;

export function Opening() {
  const root = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const wall = useRef<HTMLImageElement>(null);
  const name = useRef<HTMLDivElement>(null);
  const slot = useRef<HTMLDivElement>(null);
  const eye = useRef<HTMLDivElement>(null);
  const shadow = useRef<HTMLDivElement>(null);
  const mask = useRef<HTMLDivElement>(null);
  const globe = useRef<HTMLDivElement>(null);
  const whole = useRef<HTMLCanvasElement>(null);
  const layers = useRef<HTMLDivElement>(null);
  const parts = useRef<Partial<Record<Part, HTMLDivElement | null>>>({});
  const names = useRef<(HTMLLIElement | null)[]>([]);
  const near = useRef<(HTMLImageElement | null)[]>([]);
  const words = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLAnchorElement>(null);
  const line = useRef<HTMLParagraphElement>(null);
  const caption = useRef<HTMLParagraphElement>(null);
  const [pinned, setPinned] = useState(false);
  const [axis, setAxis] = useState<Axis>("wide");
  const again = useRef<() => void>(null);

  useEffect(() => {
    const header = document.getElementById("site-header");
    const box = stage.current;
    if (!box || !header) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
    const mouse = window.matchMedia("(hover: hover) and (pointer: fine)");
    let layout: Layout | null = null;
    let held = false;
    let frame = 0;
    let before = 0;
    let turn: Turn | null = null;
    const aim = { x: 0, y: 0 };
    const sway = { x: 0, y: 0 };

    function measure() {
      // On the way to another page the elements go first, and the observers only then.
      if (!root.current) return;
      const outer = box!.getBoundingClientRect();
      const middle = slot.current!.getBoundingClientRect();
      // The slot holds one pixel-exact copy of the CSS radius, which no transform touches.
      const radius = slot.current!.querySelector<HTMLElement>("[data-ruler]")!.offsetWidth;
      const place = button.current!.getBoundingClientRect();
      layout = {
        width: outer.width,
        height: outer.height,
        eye: { x: middle.left - outer.left + middle.width / 2, y: middle.top - outer.top + radius, radius },
        menu: header!.offsetHeight,
        button: place.top - outer.top,
        density: window.devicePixelRatio || 1,
      };
      held = !calm.matches && canPin(layout);
      setPinned(held);
      setAxis(axisOf(layout));
      if (held) {
        // The eye joins the page only once the scene is held, and then this runs again.
        if (mask.current && globe.current && whole.current) {
          if (turn?.axis !== axisOf(layout) || turn.canvas !== whole.current) {
            turn?.stop();
            turn = loadTurn(axisOf(layout), whole.current, draw);
          }
          globe.current.style.setProperty("--mm", `${openView(layout).size}px`);
          const { top, bottom } = edges(layout);
          mask.current.style.maskImage = `linear-gradient(transparent ${top - 6}px, #000 ${top + 30}px${bottom === null ? "" : `, #000 ${bottom - 30}px, transparent ${bottom}px`})`;
        }
        header!.style.position = "fixed";
        const wide = isWide(layout);
        const close = closeUp(layout);
        const reach = close.size * IRIS;
        Object.assign(line.current!.style, wide ? { top: `${close.y}px`, left: "", width: `${close.x - reach - 96}px`, translate: "0 -50%" } : { top: `${close.y + reach + 14}px`, left: "0", width: "100%", translate: "" });
        // The row climbs to the right, so on wide screens there is room next to the button.
        Object.assign(caption.current!.style, wide ? { right: `${outer.right - place.left + 32}px`, bottom: `${outer.bottom - place.bottom}px` } : { right: "", bottom: `${layout.height - layout.button + 12}px` });
      } else letGo();
      draw();
    }

    function letGo() {
      header!.style.position = "";
      header!.style.translate = "";
    }

    function render(now: number) {
      frame = 0;
      if (!layout || !root.current) return;
      const follow = 1 - Math.exp((-SLOW * Math.min(50, now - before)) / 1000);
      before = now;
      sway.x += (aim.x - sway.x) * follow;
      sway.y += (aim.y - sway.y) * follow;

      const top = -root.current.getBoundingClientRect().top;
      const end = LENGTH * layout.height;
      const t = held ? Math.min(LENGTH, Math.max(0, top / layout.height)) : 0;
      const pose = poseAt(t, layout);
      if (held) header!.style.translate = `0 ${Math.min(0, end - top)}px`;
      const { x, y, radius } = layout.eye;
      const scale = (pose.size * IRIS) / radius;
      const closer = scale - 1;
      const drift = (amount: number) => `${(-sway.x * amount).toFixed(2)}px, ${(-sway.y * amount).toFixed(2)}px`;

      wall.current!.style.transform = `translate(${drift(SWAY.wall)}) scale(${(1 + 0.12 * Math.max(0, closer)).toFixed(4)})`;
      name.current!.style.transform = `translate(${drift(SWAY.name)}) scale(${(1 + 0.05 * Math.max(0, closer)).toFixed(4)})`;
      show(name.current, pose.name);

      const [atX, atY] = [pose.x - sway.x * SWAY.eye, pose.y - sway.y * SWAY.eye];
      eye.current!.style.transform = `translate(${(atX - x).toFixed(2)}px, ${(atY - y).toFixed(2)}px) scale(${(scale / SPARE).toFixed(5)})`;
      // Until the first picture of the whole eye is there, the iris has to stay.
      const ready = turn?.show(pose.turn) ?? false;
      eye.current!.style.opacity = (ready ? Math.max(FAINT, pose.iris) : 1).toFixed(3);
      const round = scale * (1 + 0.8 * pose.globe);
      shadow.current!.style.transform = `translate(${(atX - x + 0.26 * radius * round).toFixed(1)}px, ${(atY - y + 0.3 * radius * round).toFixed(1)}px) scale(${round.toFixed(4)})`;
      show(shadow.current, 1 - pose.apart);

      if (held && globe.current) {
        globe.current.style.transform = `translate(${atX.toFixed(2)}px, ${atY.toFixed(2)}px) scale(${(pose.size / openView(layout).size).toFixed(5)})`;
        show(whole.current, pose.globe * (pose.parts < 1 ? 1 : 0));
        layers.current!.style.opacity = Math.max(FAINT, pose.parts).toFixed(3);
        const now = axisOf(layout);
        PARTS.forEach((part, i) => {
          const element = parts.current[part];
          if (!element) return;
          element.style.transform = shift(now, part, pose.apart);
          element.style.visibility = isAwake(t, i) ? "visible" : "hidden";
          if (part === "stopper") element.style.opacity = Math.max(0, 1 - 4 * pose.apart).toFixed(3);
          // Lying on the eye, the cornea is as clear as glass. It only shows itself as it leaves.
          if (part === "cornea") element.style.opacity = Math.min(1, 0.25 + 3 * pose.apart).toFixed(3);
        });
        NAMES.forEach((_, i) => {
          const seen = nameAt(t, i);
          show(names.current[i], seen);
          names.current[i]?.style.setProperty("--drawn", seen.toFixed(3));
        });
      }

      NEAR.forEach(({ depth, side }, i) => {
        const element = near.current[i];
        if (!element) return;
        const out = side * pose.past * (0.35 + 0.4 * depth) * Math.max(layout!.width, layout!.height * 0.8);
        element.style.transform = `translate(${(out - sway.x * SWAY.near * depth).toFixed(2)}px, ${(-sway.y * SWAY.near * depth).toFixed(2)}px) scale(${(1 + 0.8 * depth * pose.past).toFixed(4)})`;
        element.style.opacity = pose.past < 1 ? "" : `${FAINT}`;
      });

      show(words.current, pose.words);
      show(line.current, pose.line);
      show(caption.current, pose.caption);
      if (Math.hypot(aim.x - sway.x, aim.y - sway.y) > 0.002) draw();
    }
    function draw() {
      if (!frame) frame = requestAnimationFrame(render);
    }

    function onScroll() {
      if (held) draw();
    }
    function onMouse(event: PointerEvent) {
      if (event.pointerType !== "mouse" || calm.matches || !mouse.matches || window.scrollY > (LENGTH + 1) * window.innerHeight) return;
      aim.x = (2 * event.clientX) / window.innerWidth - 1;
      aim.y = (2 * event.clientY) / window.innerHeight - 1;
      if (!frame) before = performance.now();
      draw();
    }

    again.current = measure;
    const resized = new ResizeObserver(measure);
    [box, slot.current!, button.current!, header].forEach((element) => resized.observe(element));
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pointermove", onMouse, { passive: true });
    calm.addEventListener("change", measure);
    return () => {
      resized.disconnect();
      cancelAnimationFrame(frame);
      turn?.stop();
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pointermove", onMouse);
      calm.removeEventListener("change", measure);
      letGo();
    };
  }, []);
  useEffect(() => again.current?.(), [pinned, axis]);

  return (
    <section ref={root} aria-label="RetinaScope AI" className="low-key relative" style={pinned ? { height: `calc(${LENGTH + 1} * 100svh)` } : undefined}>
      <div ref={stage} className={`h-svh min-h-80 overflow-hidden ${pinned ? "sticky top-0" : "relative"}`}>
        <picture>
          <source media="(max-aspect-ratio: 1/1)" srcSet="/opening/wall-tall.webp" />
          <img ref={wall} src="/opening/wall-wide.webp" alt="" width={2400} height={1500} fetchPriority="high" className="absolute -inset-3 h-[calc(100%+1.5rem)] w-[calc(100%+1.5rem)] max-w-none object-cover will-change-transform" />
        </picture>

        <div className="absolute inset-0 flex flex-col px-4 pt-[6.4rem] pb-6 sm:px-10 sm:pt-20 lg:px-14 short:pb-4">
          <div ref={name} aria-hidden="true" className="text-lamp will-change-transform">
            <svg viewBox={`0 0 ${ONE_LINE.width} ${ONE_LINE.height}`} fill="currentColor" className="block w-full upright:hidden">
              <path d={ONE_LINE.path} />
            </svg>
            <svg viewBox={`0 0 ${TWO_LINES.width} ${TWO_LINES.height}`} fill="currentColor" className="hidden w-full upright:block">
              <path d={TWO_LINES.path} />
            </svg>
          </div>

          {/* The top of the eye stands in front of the letters. */}
          <div ref={slot} className="@container-size relative -mt-[1.55%] mb-5 min-h-0 flex-1 [--radius:min(50cqh,34cqw)] upright:-mt-[2.9%] upright:[--radius:min(50cqh,39cqw)] short:mb-3">
            <div data-ruler className="invisible absolute h-px w-(--radius)" />
            <div className="absolute top-(--radius) left-1/2">
              <div
                ref={shadow}
                className="absolute -top-[calc(var(--radius)*1.35)] -left-[calc(var(--radius)*1.35)] size-[calc(var(--radius)*2.7)] bg-radial from-black/75 from-35% to-transparent to-70% will-change-transform"
                style={{ transform: "translate(calc(var(--radius) * 0.26), calc(var(--radius) * 0.3))" }}
              />
              <div ref={eye} className="absolute origin-top-left will-change-transform" style={{ transform: `scale(${1 / SPARE})` }}>
                <img
                  src="/opening/iris-1200.webp"
                  srcSet="/opening/iris-1200.webp 1200w, /opening/iris-2048.webp 2048w"
                  sizes="(max-aspect-ratio: 1/1) 100vw, 75vh"
                  alt=""
                  width={2048}
                  height={2048}
                  fetchPriority="high"
                  className="absolute max-w-none"
                  style={{ width: `calc(var(--radius) * ${2 * SPARE})`, height: `calc(var(--radius) * ${2 * SPARE})`, left: `calc(var(--radius) * ${-SPARE})`, top: `calc(var(--radius) * ${-SPARE})` }}
                />
              </div>
            </div>
            {NEAR.map(({ src, width, height, place }, i) => (
              <img
                key={src}
                ref={(element) => {
                  near.current[i] = element;
                }}
                src={`/opening/${src}.webp`}
                alt=""
                width={width}
                height={height}
                className={`pointer-events-none absolute h-auto max-w-none will-change-transform ${place}`}
              />
            ))}
          </div>

          <div className="relative flex items-center justify-between gap-x-10 gap-y-4 upright:flex-col upright:items-start">
            <div ref={words} className="flex items-center gap-x-10 gap-y-3 upright:flex-col upright:items-start short:gap-x-7">
              <h1 className="chart-text text-3xl whitespace-nowrap sm:text-4xl short:text-2xl upright:short:text-3xl">Look closer</h1>
              <p className="max-w-[58ch] text-base leading-snug sm:text-lg sm:leading-snug short:text-base short:leading-snug">
                RetinaScope AI reads OCT scans of the retina for macular degeneration and diabetic swelling, and says so when it isn’t
                sure.
              </p>
            </div>
            <Link ref={button} href="/studio" className="button z-10 shrink-0 bg-amber text-limbus hover:bg-white">
              Read a scan
            </Link>
          </div>
        </div>

        <p ref={line} hidden={!pinned} className="pointer-events-none invisible absolute px-4 text-4xl leading-[1.05] font-bold tracking-tight text-balance opacity-0 sm:left-10 sm:px-0 lg:left-14 lg:text-[length:clamp(3rem,4.2vw,6.5rem)] upright:text-center upright:text-[length:min(8.4vw,3.25rem)] upright:whitespace-nowrap">
          {LINE}
        </p>
        {pinned && (
          <div ref={mask} className="pointer-events-none absolute inset-0">
            <div ref={globe} className="absolute top-0 left-0 origin-top-left will-change-transform">
              <canvas ref={whole} className="invisible absolute max-w-none" />
              <div ref={layers} className="opacity-0">
                <Layers
                  axis={axis}
                  apart={0}
                  onPart={(part) => (element) => {
                    parts.current[part] = element;
                  }}
                />
              </div>
              <Names
                axis={axis}
                onName={(i) => (element) => {
                  names.current[i] = element;
                }}
              />
            </div>
          </div>
        )}
        <p ref={caption} hidden={!pinned} className="pointer-events-none invisible absolute max-w-[34ch] text-right text-[0.95rem] leading-snug opacity-0 sm:text-lg upright:inset-x-4 upright:max-w-none upright:text-left upright:sm:inset-x-10">
          {ORIGIN}
        </p>
        <div aria-hidden="true" className="lights-up pointer-events-none absolute inset-0 z-20 bg-pupil" />
      </div>

      {!pinned && (
        <div className="grid gap-14 px-6 py-20 sm:px-10 lg:px-14">
          <p className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{LINE}</p>
          <figure className="@container relative">
            <Still axis={axis} />
            <figcaption className="mt-8 max-w-[60ch]">{ORIGIN}</figcaption>
          </figure>
        </div>
      )}
    </section>
  );
}

/** The opened eye as one still picture, for low windows and for people who don't want motion. */
function Still({ axis }: { axis: Axis }) {
  const { left, right, top, bottom } = row(axis);
  // Room for the names: above, below and to the right of a lying eye, only to the right of a standing one.
  const size = axis === "wide" ? { "--mm": `calc((100cqw - 6rem) / ${(right - left).toFixed(2)})` } : { "--mm": `calc((100cqw - 8.5rem) / ${(right - left).toFixed(2)})` };
  const [above, below] = axis === "wide" ? ["4.5rem", "4.5rem"] : ["0rem", "4rem"];
  return (
    <div style={{ ...size, height: `calc(${mm(bottom - top)} + ${above} + ${below})` } as CSSProperties}>
      <div className="absolute" style={{ marginLeft: mm(-left), marginTop: `calc(${mm(-top)} + ${above})` }}>
        <Layers axis={axis} apart={1} lazy />
        <Names axis={axis} />
      </div>
    </div>
  );
}
