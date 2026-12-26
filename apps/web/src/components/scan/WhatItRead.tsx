"use client";

import { useEffect, useRef, useState } from "react";
import data from "@/data/scans.json";
import type { OpenScan } from "./ScanProvider";

const [WIDTH, HEIGHT] = data.steps.size;

/** The visitor's scan the way the model got it: cut out, fitted into its frame, and once more mirrored. */
export function WhatItRead({ scan, crop }: { scan: OpenScan; crop: [number, number, number, number] }) {
  const canvases = [useRef<HTMLCanvasElement>(null), useRef<HTMLCanvasElement>(null)];
  const [shown, setShown] = useState(false);
  const [plain, mirrored] = canvases;

  useEffect(() => {
    const picture = new Image();
    let stopped = false;
    picture.onload = () => {
      if (stopped) return;
      const [left, top, right, bottom] = crop;
      const [x, y] = [left * picture.naturalWidth, top * picture.naturalHeight];
      const [width, height] = [(right - left) * picture.naturalWidth, (bottom - top) * picture.naturalHeight];
      const fit = Math.min(WIDTH / width, HEIGHT / height);
      for (const [canvas, side] of [[plain.current, 1], [mirrored.current, -1]] as const) {
        const pen = canvas?.getContext("2d");
        if (!pen) return;
        pen.fillStyle = "#000";
        pen.fillRect(0, 0, WIDTH, HEIGHT);
        pen.save();
        pen.translate(WIDTH / 2, HEIGHT / 2);
        pen.scale(side, 1);
        pen.imageSmoothingQuality = "high";
        pen.drawImage(picture, x, y, width, height, (-width * fit) / 2, (-height * fit) / 2, width * fit, height * fit);
        pen.restore();
      }
      setShown(true);
    };
    picture.src = scan.url;
    return () => {
      stopped = true;
    };
  }, [scan.url, crop, plain, mirrored]);

  return (
    <div className={`mt-8 ${shown ? "" : "hidden"}`}>
      <h3 className="text-xl font-bold">What the model read</h3>
      <div className="mt-3 flex gap-1 px-2 perspective-[40rem]">
        {canvases.map((canvas, i) => (
          <canvas
            key={i}
            ref={canvas}
            width={WIDTH}
            height={HEIGHT}
            role="img"
            aria-label={i ? "The same part, mirrored" : "The part of your scan that the model read"}
            className={`w-1/2 bg-black ${i ? "origin-left rotate-y-[-14deg]" : "origin-right rotate-y-[14deg]"}`}
          />
        ))}
      </div>
      <p className="mt-3">
        It cut this part out of the picture, fitted it into {WIDTH} × {HEIGHT} pixels, and read it twice, once mirrored. If the
        retina isn’t all in here, don’t trust the answer. Crop the picture yourself and try again.
      </p>
    </div>
  );
}
