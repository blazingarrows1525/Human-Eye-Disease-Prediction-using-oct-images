"use client";

import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";

const ZOOM = 2.6;
const STEP = 0.04;
const ARROWS: Record<string, readonly [number, number]> = {
  ArrowLeft: [-STEP, 0],
  ArrowRight: [STEP, 0],
  ArrowUp: [0, -STEP],
  ArrowDown: [0, STEP],
};

interface Lens {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface ScanViewProps {
  src: string;
  alt: string;
  /** Width over height, when it's known before the picture has loaded. */
  aspect?: number;
  /** The same scan with the model's attention painted on it, and how strongly to show it, from 0 to 1. */
  heat?: string | null;
  heatAmount?: number;
  reading?: boolean;
  onUndisplayable?: () => void;
  /** Pins, placed as percentages of the scan. */
  children?: ReactNode;
  className?: string;
}

const clamp = (value: number) => Math.min(1, Math.max(0, value));

/** A scan on black with a magnifying lens that follows the pointer, a finger or the arrow keys. */
export function ScanView({
  src,
  alt,
  aspect: known,
  heat,
  heatAmount = 0,
  reading = false,
  onUndisplayable,
  children,
  className = "",
}: ScanViewProps) {
  const [lens, setLens] = useState<Lens | null>(null);
  const [aspect, setAspect] = useState(known ?? 1.6);
  const picture = useRef<HTMLImageElement>(null);

  function measure() {
    const { naturalWidth = 0, naturalHeight = 0 } = picture.current ?? {};
    if (naturalWidth && naturalHeight) setAspect(naturalWidth / naturalHeight);
  }
  // A picture can finish loading before React is listening for it.
  useEffect(measure, [src]);

  function follow(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    setLens({
      x: clamp((event.clientX - box.left) / box.width),
      y: clamp((event.clientY - box.top) / box.height),
      width: box.width,
      height: box.height,
    });
  }

  function nudge(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") setLens(null);
    const move = ARROWS[event.key];
    if (!move) return;
    event.preventDefault();
    const { width, height } = event.currentTarget.getBoundingClientRect();
    setLens((now) => ({ x: clamp((now?.x ?? 0.5) + move[0]), y: clamp((now?.y ?? 0.5) + move[1]), width, height }));
  }

  return (
    <div
      role="group"
      tabIndex={0}
      aria-label="Scan with magnifier. Arrow keys move it, Escape puts it away."
      onPointerMove={follow}
      onPointerDown={follow}
      onPointerLeave={() => setLens(null)}
      onBlur={() => setLens(null)}
      onKeyDown={nudge}
      className={`relative cursor-crosshair touch-pan-y outline-offset-8 transition-transform duration-1000 ease-[cubic-bezier(0.3,0,0.1,1)] transform-3d ${reading ? "scale-82 rotate-x-[14deg] rotate-y-[-26deg]" : ""} ${className}`}
      style={{ width: `min(100%, calc(var(--scan-height, 60svh) * ${aspect}))` }}
    >
      <img
        ref={picture}
        src={src}
        alt={alt}
        draggable={false}
        onLoad={measure}
        onError={onUndisplayable}
        className="block h-auto w-full select-none"
      />
      {heat && (
        <img
          src={heat}
          alt=""
          draggable={false}
          className="heat-in absolute inset-0 h-full w-full transition-opacity duration-500 select-none"
          style={{ opacity: heatAmount }}
        />
      )}
      {reading && <span className="scan-beam" />}
      {reading && [1, 2, 3].map((depth) => (
        <img key={depth} src={src} alt="" className="scan-echo absolute inset-0 h-full w-full" style={{ "--depth": depth } as CSSProperties} />
      ))}
      {children}
      {lens && !reading && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute z-10 size-52 -translate-1/2 overflow-hidden rounded-full bg-black shadow-[0_0_0_2px_#fff,0_10px_40px_rgb(0_0_0/0.8)]"
          style={{ left: `${lens.x * 100}%`, top: `${lens.y * 100}%` }}
        >
          <span
            className="absolute top-1/2 left-1/2 block"
            style={{
              width: lens.width * ZOOM,
              height: lens.height * ZOOM,
              transform: `translate(${-lens.x * 100}%, ${-lens.y * 100}%)`,
            }}
          >
            <img src={src} alt="" className="absolute inset-0 h-full w-full max-w-none" />
            {heat && <img src={heat} alt="" className="absolute inset-0 h-full w-full max-w-none" style={{ opacity: heatAmount }} />}
          </span>
        </span>
      )}
    </div>
  );
}
