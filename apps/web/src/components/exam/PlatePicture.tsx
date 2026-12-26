"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { makePlate, type Dot } from "@/lib/sight/draw";
import { dice } from "@/lib/sight/simulate";

/** A plate of dots on black, `size` device pixels wide. */
export function PlatePicture({ dots, size, dpr, className = "" }: { dots: Dot[]; size: number; dpr: number; className?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useLayoutEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    element.width = element.height = Math.round(size);
    pen.translate(size / 2, size / 2);
    for (const { x, y, radius, rgb } of dots) {
      pen.fillStyle = `rgb(${rgb.join(" ")})`;
      pen.beginPath();
      pen.arc(x * size, -y * size, radius * size, 0, 2 * Math.PI);
      pen.fill();
    }
  }, [dots, size]);

  return <canvas ref={canvas} aria-hidden="true" className={className} style={{ width: size / dpr }} />;
}

const SAMPLE = 720;

/** An easy plate whose ring opens at the top. */
export function SamplePlate({ className = "" }: { className?: string }) {
  const [dots, setDots] = useState<Dot[]>([]);
  useEffect(() => setDots(makePlate({ axis: "protan", step: 0.06, direction: 2, roll: dice(4) })), []);
  return (
    <span className={`block ${className}`}>
      <PlatePicture dots={dots} size={SAMPLE} dpr={1} className="block w-full!" />
    </span>
  );
}
