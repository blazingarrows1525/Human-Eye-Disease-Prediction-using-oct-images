"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";

const NAMES = ["Right", "Upper right", "Top", "Upper left", "Left", "Lower left", "Bottom", "Lower right"];
const ARROWS: Record<string, [number, number]> = { ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowLeft: [-1, 0], ArrowDown: [0, -1] };
const NUMPAD: Record<string, number> = { Numpad6: 0, Numpad9: 1, Numpad8: 2, Numpad7: 3, Numpad4: 4, Numpad1: 5, Numpad2: 6, Numpad3: 7 };
const [INNER, OUTER] = [40, 49];

/** The free space in the middle, as a share of the dial's width. */
export const DIAL_ROOM = 0.72;

type Choices = 4 | 5 | 8;
/** Five leaves out the bottom, for people who point with an arm. */
const DIRECTIONS: Record<Choices, number[]> = { 4: [0, 2, 4, 6], 5: [0, 1, 2, 3, 4], 8: [0, 1, 2, 3, 4, 5, 6, 7] };

function wedge(direction: number, choices: Choices): string {
  const middle = direction * 45;
  const half = (choices === 4 ? 45 : 22.5) - 1.5;
  const at = (degrees: number, r: number) => {
    const angle = (degrees * Math.PI) / 180;
    return `${(r * Math.cos(angle)).toFixed(2)} ${(-r * Math.sin(angle)).toFixed(2)}`;
  };
  return `M${at(middle - half, INNER)}A${INNER} ${INNER} 0 0 0 ${at(middle + half, INNER)}L${at(middle + half, OUTER)}A${OUTER} ${OUTER} 0 0 1 ${at(middle - half, OUTER)}Z`;
}

interface DialProps {
  size: number;
  choices: Choices;
  /** Colors for the parts of the dial, at rest and when chosen. */
  tone: { rest: string; chosen: string };
  /** The part somebody's arm points at, and how much of the wait is over, from 0 to 1. */
  aim?: { direction: number; share: number } | null;
  onAnswer: (direction: number) => void;
  children: ReactNode;
}

/** The answer pad: tap the side the gap is on, or press that arrow key. Two arrows at once make a corner. */
export function Dial({ size, choices, tone, aim, onAnswer, children }: DialProps) {
  const [chosen, setChosen] = useState<number | null>(null);
  const answer = useRef((_: number) => {});
  useEffect(() => {
    answer.current = (direction) => {
      if (!DIRECTIONS[choices].includes(direction)) return;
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
        {DIRECTIONS[choices].map((direction) => (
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
        {aim && <path d={wedge(aim.direction, choices)} fill={tone.chosen} opacity={0.25 + 0.75 * aim.share} className="pointer-events-none" />}
      </svg>
      {children}
    </div>
  );
}
