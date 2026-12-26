"use client";

import { useLayoutEffect, useRef } from "react";
import { drawRing } from "@/lib/sight/draw";

interface RingPictureProps {
  /** In device pixels. */
  gap: number;
  direction: number;
  background: number;
  ink: number;
  /** The screen's pixel ratio, so the ring is drawn again when the page is zoomed. */
  dpr: number;
}

/** A ring drawn pixel for pixel. The browser must not stretch or shift it by even half a pixel, or it blurs. */
export function RingPicture({ gap, direction, background, ink, dpr }: RingPictureProps) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useLayoutEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    const { pixels, size } = drawRing({ gap, direction, background, ink, roll: Math.random });
    element.width = element.height = size;
    element.style.width = element.style.height = `${size / dpr}px`;
    pen.putImageData(new ImageData(pixels, size, size), 0, 0);
    element.style.translate = "none";
    const { left, top } = element.getBoundingClientRect();
    const nudge = (n: number) => (Math.round(n * dpr) - n * dpr) / dpr;
    element.style.translate = `${nudge(left)}px ${nudge(top)}px`;
  }, [gap, direction, background, ink, dpr]);

  return <canvas ref={canvas} aria-hidden="true" className="max-w-none" />;
}
