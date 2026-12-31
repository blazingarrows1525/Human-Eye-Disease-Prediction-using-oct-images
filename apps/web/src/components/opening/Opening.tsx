"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { canPin, closeUp, isWide, LENGTH, OPEN, openView, poseAt, type Layout } from "./camera";
import { ONE_LINE, TWO_LINES } from "./letters";
import { arrange, Name, NAMES, SPARE, Stack } from "./Stack";

const SHUT = { tilt: 0, iris: 0, scan: 0, float: 0 };
const OPENED = { ...OPEN, scan: 1 };
/** Both lines are said again further down, where the scan is explained. */
const LINE = "Nothing touches the eye.";
const ORIGIN = "The iris, retina and scan are real pictures, from three different people.";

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

export function Opening() {
  const root = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const wall = useRef<HTMLImageElement>(null);
  const name = useRef<HTMLDivElement>(null);
  const slot = useRef<HTMLDivElement>(null);
  const eye = useRef<HTMLDivElement>(null);
  const shadow = useRef<HTMLDivElement>(null);
  const turn = useRef<HTMLDivElement>(null);
  const retina = useRef<HTMLImageElement>(null);
  const float = useRef<HTMLDivElement>(null);
  const scan = useRef<HTMLImageElement>(null);
  const iris = useRef<HTMLImageElement>(null);
  const near = useRef<(HTMLImageElement | null)[]>([]);
  const words = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLAnchorElement>(null);
  const line = useRef<HTMLParagraphElement>(null);
  const caption = useRef<HTMLParagraphElement>(null);
  const names = useRef<HTMLDivElement>(null);
  const [pinned, setPinned] = useState(false);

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
      if (held) {
        header!.style.position = "fixed";
        const wide = isWide(layout);
        const close = closeUp(layout);
        const open = openView(layout);
        const reach = close.scale * radius;
        Object.assign(line.current!.style, wide ? { top: `${close.y}px`, left: "", width: `${close.x - reach - 96}px`, translate: "0 -50%" } : { top: `${close.y + reach + 14}px`, left: "0", width: "100%", translate: "" });
        names.current!.style.setProperty("--radius", `${open.scale * radius}px`);
        Object.assign(names.current!.style, { left: `${open.x}px`, top: `${open.y}px` });
        caption.current!.style.top = wide ? "" : `${layout.button - 60}px`;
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
      const pose = poseAt(held ? Math.min(LENGTH, Math.max(0, top / layout.height)) : 0, layout);
      if (held) header!.style.translate = `0 ${Math.min(0, end - top)}px`;
      const { x, y, radius } = layout.eye;
      const closer = pose.scale - 1;
      const shift = (amount: number) => `${(-sway.x * amount).toFixed(2)}px, ${(-sway.y * amount).toFixed(2)}px`;

      wall.current!.style.transform = `translate(${shift(SWAY.wall)}) scale(${(1 + 0.12 * Math.max(0, closer)).toFixed(4)})`;
      name.current!.style.transform = `translate(${shift(SWAY.name)}) scale(${(1 + 0.05 * Math.max(0, closer)).toFixed(4)})`;
      show(name.current, pose.name);

      const moved = `translate(${(pose.x - x - sway.x * SWAY.eye).toFixed(2)}px, ${(pose.y - y - sway.y * SWAY.eye).toFixed(2)}px)`;
      eye.current!.style.transform = `${moved} scale(${(pose.scale / SPARE).toFixed(5)})`;
      const at = arrange(pose);
      turn.current!.style.transform = at.turn;
      iris.current!.style.transform = at.iris;
      float.current!.style.transform = at.float;
      scan.current!.style.transform = at.scan;
      retina.current!.style.visibility = at.hidden ? "hidden" : "visible";
      const flat = Math.cos((pose.tilt * Math.PI) / 180);
      shadow.current!.style.transform = `${moved} translate(${(0.26 * radius * pose.scale).toFixed(1)}px, ${(0.3 * radius * pose.scale * (0.6 + 0.4 * flat)).toFixed(1)}px) scale(${pose.scale.toFixed(4)}, ${(pose.scale * (0.35 + 0.65 * flat)).toFixed(4)})`;

      NEAR.forEach(({ depth, side }, i) => {
        const element = near.current[i];
        if (!element) return;
        const out = side * pose.past * (0.35 + 0.4 * depth) * Math.max(layout!.width, layout!.height * 0.8);
        element.style.transform = `translate(${(out - sway.x * SWAY.near * depth).toFixed(2)}px, ${(-sway.y * SWAY.near * depth).toFixed(2)}px) scale(${(1 + 0.8 * depth * pose.past).toFixed(4)})`;
        element.style.visibility = pose.past < 1 ? "visible" : "hidden";
      });

      show(words.current, pose.words);
      show(line.current, pose.line);
      show(caption.current, pose.caption);
      NAMES.forEach(({ part }, i) => {
        const element = names.current?.children[i] as HTMLElement | undefined;
        if (!element) return;
        show(element, pose.labels[part]);
        element.style.setProperty("--drawn", pose.labels[part].toFixed(3));
      });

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

    const resized = new ResizeObserver(measure);
    [box, slot.current!, button.current!, header].forEach((element) => resized.observe(element));
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pointermove", onMouse, { passive: true });
    calm.addEventListener("change", measure);
    return () => {
      resized.disconnect();
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pointermove", onMouse);
      calm.removeEventListener("change", measure);
      letGo();
    };
  }, []);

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
                <Stack first parts={SHUT} refs={{ turn, retina, float, scan, iris }} sizes="(max-aspect-ratio: 1/1) 100vw, 75vh" />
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
            <Link ref={button} href="/studio" className="button shrink-0 bg-amber text-limbus hover:bg-white">
              Read a scan
            </Link>
          </div>
        </div>

        <p ref={line} hidden={!pinned} className="pointer-events-none invisible absolute px-4 text-4xl leading-[1.05] font-bold tracking-tight text-balance opacity-0 sm:left-10 sm:px-0 lg:left-14 lg:text-[length:clamp(3rem,4.2vw,6.5rem)] upright:text-center upright:text-[length:min(8.4vw,3.25rem)] upright:whitespace-nowrap">
          {LINE}
        </p>
        <div ref={names} hidden={!pinned} className="pointer-events-none absolute text-base [--lead:4.5rem] sm:text-lg upright:[--lead:0.5rem]">
          {NAMES.map(({ part, name, at }) => (
            <Name key={part} name={name} at={at} />
          ))}
        </div>
        <p ref={caption} hidden={!pinned} className="pointer-events-none invisible absolute left-4 max-w-[34ch] text-[0.95rem] leading-snug opacity-0 sm:left-10 sm:text-lg lg:left-14 bottom-8 upright:bottom-auto upright:right-4 upright:max-w-none">
          {ORIGIN}
        </p>
        <div aria-hidden="true" className="lights-up pointer-events-none absolute inset-0 bg-pupil" />
      </div>

      {!pinned && (
        <div className="grid gap-14 px-6 py-20 sm:px-10 lg:px-14">
          <p className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{LINE}</p>
          <figure className="mx-auto w-full max-w-2xl [--lead:0.5rem] [--radius:min(8.5rem,27vw)] sm:[--lead:4rem]">
            <div className="relative" style={{ height: "calc(var(--radius) * 2.5)" }}>
              <div className="absolute left-[calc(var(--radius)*1.1)] sm:left-[42%]" style={{ top: "calc(var(--radius) * 1.98)" }}>
                <div className="absolute origin-top-left" style={{ transform: `scale(${1 / SPARE})` }}>
                  <Stack parts={OPENED} sizes="18rem" />
                </div>
                {NAMES.map(({ part, name, at }) => (
                  <Name key={part} name={name} at={at} />
                ))}
              </div>
            </div>
            <figcaption className="mt-8 max-w-[52ch]">{ORIGIN}</figcaption>
          </figure>
        </div>
      )}
    </section>
  );
}
