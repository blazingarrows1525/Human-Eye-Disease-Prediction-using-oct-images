"use client";

import { useEffect, useRef, useState, type PointerEvent } from "react";
import { FLASH, startField, type FieldAnswer, type Point } from "@/lib/sight/field";
import { degreesToMm } from "@/lib/sight/screen";
import type { Eye } from "./tests";
import { useViewport } from "./useViewport";

/** How long the eye rests before a dot may come, and how long it has to answer, in milliseconds. */
const [REST, SURPRISE, ANSWER] = [550, 500, 1700];
export const FIELD_GRAY = `rgb(${FLASH.background} ${FLASH.background} ${FLASH.background})`;

interface FieldTestProps {
  eye: Eye;
  pixelsPerMm: number;
  /** In millimeters. */
  distance: number;
  onDone: (answer: FieldAnswer) => void;
}

/** Dots flash to the side of the point somebody looks at. They click where a dot was, and look there next. */
export function FieldTest({ eye, pixelsPerMm, distance, onDone }: FieldTestProps) {
  const { dpr } = useViewport();
  const mm = pixelsPerMm / dpr;
  const ground = useRef<HTMLDivElement>(null);
  const dot = useRef<HTMLDivElement>(null);
  const [from, setFrom] = useState<Point>([0, 0]);
  const [progress, setProgress] = useState(0);
  const click = useRef<((point: Point) => void) | null>(null);
  const finish = useRef(onDone);
  useEffect(() => {
    finish.current = onDone;
  });

  useEffect(() => {
    const element = ground.current;
    if (!element) return;
    const search = startField({ eye, distance, width: element.clientWidth / mm, height: element.clientHeight / mm, roll: Math.random });
    let timer: ReturnType<typeof setTimeout>;
    const wait = (time: number, then: () => void) => {
      timer = setTimeout(then, time);
    };

    function ask() {
      if (search.done()) return finish.current(search.result());
      const flash = search.next();
      setFrom(flash.from);
      setProgress(search.progress());

      wait(REST + SURPRISE * Math.random(), () => {
        const answer = (point: Point | null) => {
          clearTimeout(timer);
          click.current = null;
          show(null);
          search.answer(point);
          ask();
        };
        click.current = answer;
        show(flash.at);
        wait(FLASH.milliseconds, () => {
          show(null);
          wait(ANSWER, () => answer(null));
        });
      });
    }
    function show(at: Point | null) {
      if (!dot.current) return;
      dot.current.style.visibility = at ? "visible" : "hidden";
      if (at) dot.current.style.translate = `${at[0] * mm}px ${-at[1] * mm}px`;
    }
    wait(1200, ask);
    return () => {
      clearTimeout(timer);
      click.current = null;
    };
  }, [eye, distance, mm]);

  function onDown(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    click.current?.([(event.clientX - box.left - box.width / 2) / mm, (box.top + box.height / 2 - event.clientY) / mm]);
  }

  const size = degreesToMm(FLASH.degrees, distance) * mm;
  return (
    <div className="absolute inset-0 grid grid-rows-[1fr_auto] text-white">
      <div ref={ground} onPointerDown={onDown} className="relative cursor-crosshair touch-none overflow-hidden select-none">
        <div
          ref={dot}
          className="absolute top-1/2 left-1/2 rounded-full"
          style={{ visibility: "hidden", width: size, height: size, margin: -size / 2, background: `rgb(${FLASH.dot} ${FLASH.dot} ${FLASH.dot})` }}
        />
        <svg viewBox="-10 -10 20 20" aria-hidden="true" className="pointer-events-none absolute top-1/2 left-1/2 -m-[11px] w-[22px]" style={{ translate: `${from[0] * mm}px ${-from[1] * mm}px` }}>
          <path d="M-8 0H8M0 -8V8" stroke="#fff" strokeWidth="2.4" />
        </svg>
      </div>
      <p className="px-4 pb-3 text-center text-base" aria-live="off">
        Look at the cross. {eye === "right" ? "Left" : "Right"} eye covered. Click where a dot flashed. {Math.round(100 * progress)}% done
      </p>
    </div>
  );
}
