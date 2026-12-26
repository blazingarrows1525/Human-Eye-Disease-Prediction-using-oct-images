"use client";

import { useEffect, useRef, useState } from "react";
import { startLens, type ChartRow } from "./startLens";

interface LensChartProps {
  /** Must stay the same object between renders. */
  rows: ChartRow[];
  place: Parameters<typeof startLens>[0]["place"];
  className?: string;
}

/** An eye chart out of focus, with a trial lens to read it through. The words on it must also be in the page. */
export function LensChart({ rows, place, className = "" }: LensChartProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<"waiting" | "ready" | "failed">("waiting");

  useEffect(() => {
    if (!canvas.current) return;
    return startLens({
      canvas: canvas.current,
      rows,
      place,
      wander: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      onReady: () => setState("ready"),
      onFail: () => setState("failed"),
    });
  }, [rows, place]);

  return (
    <div aria-hidden="true" className={`bg-pupil ${className}`}>
      {state === "failed" ? (
        <div className="grid h-full content-start justify-items-center overflow-hidden pt-[12%] text-white">
          {rows.slice(0, 3).map((row) => (
            <span key={row.text} className="chart-title mb-[0.4em]" style={{ fontSize: `min(${row.wide * 100}cqh, ${row.wide * 60}vw)` }}>
              {row.text}
            </span>
          ))}
        </div>
      ) : (
        <canvas ref={canvas} className={`h-full w-full transition-opacity duration-700 ${state === "ready" ? "" : "opacity-0"}`} />
      )}
    </div>
  );
}
