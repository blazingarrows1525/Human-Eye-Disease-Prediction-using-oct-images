import type { CSSProperties } from "react";
import type { SiteScan } from "@/lib/scans";

/** Centered on the dot, but slid sideways where that would cross the edge of the picture. */
const KEEP_INSIDE = "max(8px - var(--x), min(-50%, 100cqw - 8px - var(--x) - 100%))";

/**
 * A dot with a leader line and a label. The parent decides where the dot goes, and sets --x to its distance from the
 * left edge of the nearest size container.
 */
export function Pin({ text, side }: { text: string; side: "above" | "below" }) {
  return (
    <>
      <span className="absolute size-2 -translate-1/2 rounded-full bg-white shadow-[0_0_0_4px_rgb(0_0_0/0.45)]" />
      <span className={`absolute left-0 h-14 w-px -translate-x-1/2 bg-white/70 ${side === "above" ? "bottom-1" : "top-1"}`} />
      <span
        className={`absolute left-0 w-max max-w-40 rounded-sm bg-black/70 px-2 py-1 text-center text-base leading-tight text-white sm:max-w-none ${
          side === "above" ? "bottom-15" : "top-15"
        }`}
        style={{ translate: KEEP_INSIDE }}
      >
        {text}
      </span>
    </>
  );
}

/** Our notes on one of the site's scans. Goes inside a ScanView. */
export function ScanPins({ pins }: { pins: SiteScan["pins"] }) {
  return pins.map(({ x, y, text, side }) => (
    <span
      key={text}
      className="pointer-events-none absolute"
      style={{ left: `${x}%`, top: `${y}%`, "--x": `${x}cqw` } as CSSProperties}
    >
      <Pin text={text} side={side} />
    </span>
  ));
}
