"use client";

import { useEffect, useRef, useState, type PointerEvent } from "react";
import type { GridAnswer } from "@/lib/sight/advice";
import { degreesToMm, type Setup } from "@/lib/sight/screen";
import { useViewport } from "./useViewport";

/** Each square fills one degree of sight, as on the printed Amsler grid. That grid is 20 squares wide. */
const HALF = 10;
const LINE = "#10252c";

export function GridTest({ setup, onDone }: { setup: Setup; onDone: (answer: GridAnswer) => void }) {
  const { width, height, dpr } = useViewport();
  const cell = Math.max(4, Math.round(degreesToMm(1, setup.distance) * setup.pixelsPerMm)) / dpr;
  const half = Math.max(3, Math.min(HALF, Math.floor(Math.min(0.94 * width, 0.64 * height) / 2 / cell)));
  const [marks, setMarks] = useState<Set<string>>(new Set());
  const question = useRef<HTMLParagraphElement>(null);
  useEffect(() => question.current?.focus({ preventScroll: true }), []);
  const brush = useRef<{ adds: boolean; x: number; y: number } | null>(null);

  function paint(event: PointerEvent<SVGSVGElement>, starting = false) {
    const box = event.currentTarget.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const square = (at: number) => Math.min(half - 1, Math.max(-half, Math.floor(at / cell) - half));
    const key = (x: number, y: number) => `${square(x)},${square(y)}`;
    if (starting) {
      event.currentTarget.setPointerCapture(event.pointerId);
      brush.current = { adds: !marks.has(key(x, y)), x, y };
    }
    const stroke = brush.current;
    if (!stroke) return;
    // A fast stroke jumps several squares at a time, so fill in what lies between.
    const steps = Math.ceil(Math.hypot(x - stroke.x, y - stroke.y) / (cell / 2)) || 1;
    const next = new Set(marks);
    for (let i = 0; i <= steps; i++) {
      const at = key(stroke.x + ((x - stroke.x) * i) / steps, stroke.y + ((y - stroke.y) * i) / steps);
      if (stroke.adds) next.add(at);
      else next.delete(at);
    }
    brush.current = { ...stroke, x, y };
    setMarks(next);
  }

  const finish = (straight: boolean) =>
    onDone({ straight, marks: straight ? [] : [...marks].map((key) => key.split(",").map(Number) as [number, number]) });

  return (
    <div className="grid justify-items-center gap-6 text-center">
      <GridPicture
        half={half}
        cell={cell}
        marks={[...marks].map((key) => key.split(",").map(Number) as [number, number])}
        className="cursor-crosshair touch-none"
        onPointerDown={(event) => paint(event, true)}
        onPointerMove={paint}
        onPointerUp={() => (brush.current = null)}
        onPointerCancel={() => (brush.current = null)}
      />
      <p ref={question} tabIndex={-1} className="max-w-[46ch]">
        Look at the dot. Are all lines straight and whole? If not, you can draw over the spots that bend, blur or vanish.
      </p>
      <div className="flex flex-wrap justify-center gap-3">
        <button
          type="button"
          onClick={() => finish(true)}
          className={`button ${marks.size ? "bg-tear hover:brightness-94" : "bg-limbus text-white hover:bg-iris"}`}
        >
          All straight and whole
        </button>
        <button
          type="button"
          onClick={() => finish(false)}
          className={`button ${marks.size ? "bg-limbus text-white hover:bg-iris" : "bg-tear hover:brightness-94"}`}
        >
          Some bend, blur or vanish
        </button>
      </div>
    </div>
  );
}

interface GridPictureProps extends React.SVGProps<SVGSVGElement> {
  half: number;
  cell: number;
  marks: [number, number][];
}

export function GridPicture({ half, cell, marks, ...rest }: GridPictureProps) {
  const size = 2 * half * cell;
  const lines = Array.from({ length: 2 * half + 1 }, (_, i) => i * cell);
  return (
    <svg width={size + 1} height={size + 1} viewBox={`-0.5 -0.5 ${size + 1} ${size + 1}`} role="img" aria-label="A grid with a dot in the middle" {...rest}>
      <rect width={size} height={size} fill="#fff" />
      {marks.map(([column, row]) => (
        <rect key={`${column},${row}`} x={(column + half) * cell} y={(row + half) * cell} width={cell} height={cell} fill="#a8201a" opacity="0.45" />
      ))}
      <path d={lines.map((at) => `M0 ${at}H${size}M${at} 0V${size}`).join("")} stroke={LINE} strokeWidth="1" shapeRendering="crispEdges" />
      <circle cx={size / 2} cy={size / 2} r={Math.max(2.5, 0.16 * cell)} fill="#000" />
    </svg>
  );
}
