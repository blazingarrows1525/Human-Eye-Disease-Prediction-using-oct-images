"use client";

import { useEffect, useRef, type ReactNode } from "react";

interface FourPlacesProps {
  /** The width of all four together, in CSS pixels. */
  size: number;
  /** What is in each place, for people who listen. */
  name: string;
  onAnswer: (place: number) => void;
  children: (place: number) => ReactNode;
}

/** Four places to choose from, by tapping one or by pressing its number. */
export function FourPlaces({ size, name, onAnswer, children }: FourPlacesProps) {
  const latest = useRef(onAnswer);
  useEffect(() => {
    latest.current = onAnswer;
  });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const place = Number(event.key) - 1;
      if (!event.repeat && [0, 1, 2, 3].includes(place)) latest.current(place);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="grid grid-cols-2" style={{ width: size, height: size }}>
      {[0, 1, 2, 3].map((place) => (
        <button
          key={place}
          type="button"
          onClick={() => onAnswer(place)}
          aria-label={`${name} ${place + 1}`}
          className="relative grid cursor-pointer touch-manipulation place-items-center outline-offset-[-6px] hover:bg-white/8"
        >
          {children(place)}
          <span aria-hidden="true" className="absolute bottom-2 left-3 text-base opacity-60">
            {place + 1}
          </span>
        </button>
      ))}
    </div>
  );
}
