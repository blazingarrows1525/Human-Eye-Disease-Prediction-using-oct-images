"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";

const NAMES = ["Right", "Upper right", "Top", "Upper left", "Left", "Lower left", "Bottom", "Lower right"];
const ARROWS: Record<string, [number, number]> = { ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowLeft: [-1, 0], ArrowDown: [0, -1] };
const NUMPAD: Record<string, number> = { Numpad6: 0, Numpad9: 1, Numpad8: 2, Numpad7: 3, Numpad4: 4, Numpad1: 5, Numpad2: 6, Numpad3: 7 };
const [INNER, OUTER] = [40, 49];

/** The free space in the middle, as a share of the dial's width. */
export const DIAL_ROOM = 0.72;

function wedge(direction: number, choices: number): string {
  const middle = direction * 45;
  const half = 180 / choices - 1.5;
  const at = (degrees: number, r: number) => {
    const angle = (degrees * Math.PI) / 180;
    return `${(r * Math.cos(angle)).toFixed(2)} ${(-r * Math.sin(angle)).toFixed(2)}`;
  };
  return `M${at(middle - half, INNER)}A${INNER} ${INNER} 0 0 0 ${at(middle + half, INNER)}L${at(middle + half, OUTER)}A${OUTER} ${OUTER} 0 0 1 ${at(middle - half, OUTER)}Z`;
}

interface DialProps {
  size: number;
  choices: 4 | 8;
  /** Colors for the parts of the dial, at rest and when chosen. */
  tone: { rest: string; chosen: string };
  onAnswer: (direction: number) => void;
  children: ReactNode;
}

/** The answer pad: tap the side the gap is on, or press that arrow key. Two arrows at once make a corner. */
export function Dial({ size, choices, tone, onAnswer, children }: DialProps) {
  const [chosen, setChosen] = useState<number | null>(null);
  const answer = useRef((_: number) => {});
  useEffect(() => {
    answer.current = (direction) => {
      if (direction % (8 / choices)) return;
      setChosen(direction);
      onAnswer(direction);
    };
  });

  useEffect(() => {
    if (chosen === null) return;
    const timer = setTimeout(() => setChosen(null), 180);
    return () => clearTimeout(timer);
  }, [chosen]);

  useEffect(() => {
    // Nobody presses two keys at exactly the same moment, so wait for the first release.
    const pressed = new Set<string>();

    function onDown(event: KeyboardEvent) {
      if (event.code in NUMPAD) {
        event.preventDefault();
        if (!event.repeat) answer.current(NUMPAD[event.code]);
      } else if (event.key in ARROWS) {
        event.preventDefault();
        if (!event.repeat) pressed.add(event.key);
      }
    }
    function onUp(event: KeyboardEvent) {
      if (!pressed.has(event.key)) return;
      const [x, y] = [...pressed].reduce(([x, y], key) => [x + ARROWS[key][0], y + ARROWS[key][1]], [0, 0]);
      pressed.clear();
      if (x || y) answer.current((Math.round(Math.atan2(y, x) / (Math.PI / 4)) + 8) % 8);
    }
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
    };
  }, []);

  return (
    <div className="relative grid touch-manipulation place-items-center select-none" style={{ width: size, height: size }}>
      <svg viewBox="-50 -50 100 100" className="absolute inset-0 h-full w-full">
        {Array.from({ length: choices }, (_, i) => (i * 8) / choices).map((direction) => (
          <path
            key={direction}
            d={wedge(direction, choices)}
            role="button"
            tabIndex={0}
            aria-label={NAMES[direction]}
            onClick={() => answer.current(direction)}
            onKeyDown={(event) => {
              if (event.key !== "Enter" && event.key !== " ") return;
              event.preventDefault();
              answer.current(direction);
            }}
            fill={chosen === direction ? tone.chosen : tone.rest}
            className="cursor-pointer transition-[fill,filter] duration-150 outline-none hover:brightness-90 focus-visible:stroke-limbus focus-visible:stroke-[0.8]"
          />
        ))}
      </svg>
      {children}
    </div>
  );
}
