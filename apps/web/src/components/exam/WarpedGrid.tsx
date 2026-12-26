"use client";

import { useEffect, useRef } from "react";

const CELLS = 20;
const POINTS = 80;

/** The grid as a swollen macula shows it: lines that should be straight lean toward a spot and break up. */
export function WarpedGrid({ className = "" }: { className?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let frame = 0;
    let visible = false;

    function draw(now: number) {
      const size = Math.round(element!.clientWidth * Math.min(window.devicePixelRatio || 1, 2));
      if (element!.width !== size) element!.width = element!.height = size;
      const strength = still ? 1 : Math.max(0, Math.sin(now / 1500)) ** 0.8;
      const [cx, cy] = [0.57, 0.46];

      function bent(x: number, y: number): [number, number] {
        const [dx, dy] = [x - cx, y - cy];
        const bump = strength * Math.exp(-(dx * dx + dy * dy) / 0.02);
        return [x + bump * (0.05 * Math.sin(dy * 26 + 1) - 0.55 * dx), y + bump * (0.05 * Math.sin(dx * 24) - 0.5 * dy)];
      }

      pen!.clearRect(0, 0, size, size);
      pen!.strokeStyle = "#10252c";
      pen!.lineWidth = Math.max(1, size / 380);
      for (let line = 0; line <= CELLS; line++) {
        for (const across of [true, false]) {
          pen!.beginPath();
          for (let i = 0; i <= POINTS; i++) {
            const [a, b] = [line / CELLS, i / POINTS];
            const [x, y] = across ? bent(b, a) : bent(a, b);
            pen!.lineTo((0.01 + 0.98 * x) * size, (0.01 + 0.98 * y) * size);
          }
          pen!.stroke();
        }
      }
      const smudge = pen!.createRadialGradient(cx * size, cy * size, 0, cx * size, cy * size, 0.13 * size);
      smudge.addColorStop(0, `rgb(120 132 136 / ${0.75 * strength})`);
      smudge.addColorStop(1, "rgb(120 132 136 / 0)");
      pen!.fillStyle = smudge;
      pen!.fillRect(0, 0, size, size);
      pen!.fillStyle = "#000";
      pen!.beginPath();
      pen!.arc(size / 2, size / 2, size / 90, 0, 7);
      pen!.fill();
      if (visible && !still) frame = requestAnimationFrame(draw);
    }

    const watcher = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      cancelAnimationFrame(frame);
      if (visible) frame = requestAnimationFrame(draw);
    });
    watcher.observe(element);
    return () => {
      cancelAnimationFrame(frame);
      watcher.disconnect();
    };
  }, []);

  return <canvas ref={canvas} aria-hidden="true" className={`block aspect-square ${className}`} />;
}
