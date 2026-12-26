"use client";

import { useRef, useState, type PointerEvent } from "react";
import { CARD } from "@/lib/sight/screen";
import { useViewport } from "./useViewport";

/** A card this wide would mean 270 pixels per inch, more than any browser reports without zooming in. */
const LARGEST = 900;

/** Finds out how large this screen's pixels are, by matching a picture to a card everybody owns. */
export function CardSize({ onDone }: { onDone: (pixelsPerMm: number) => void }) {
  const { width, height, dpr } = useViewport();
  // A phone is narrower than a card is long, so there the card stands upright.
  const upright = width < 600 && height > width;
  const across = upright ? CARD.height : CARD.width;
  const down = upright ? CARD.width : CARD.height;
  const smallest = 120;
  const largest = Math.min(width - 32, LARGEST);
  const [chosen, setChosen] = useState(() => (upright ? 0.78 * width : 340));
  const size = Math.max(smallest, Math.min(largest, chosen));
  // Only the width has to match. On a low screen the rest of the card runs off the picture, so that it can still reach its real size.
  const length = (size * down) / across;
  const room = Math.max(110, height - (width < 640 ? 330 : 290));
  const cut = length > room;
  const radius = (3.18 / across) * size;
  const drag = useRef<{ x: number; size: number; side: number } | null>(null);

  function onDown(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX, size, side: event.clientX > box.left + box.width / 2 ? 1 : -1 };
  }
  function onMove(event: PointerEvent) {
    if (drag.current) setChosen(drag.current.size + 2 * drag.current.side * (event.clientX - drag.current.x));
  }

  return (
    <div className="grid w-full max-w-2xl justify-items-center gap-6 text-center short:gap-3">
      <div>
        <h2 className="text-3xl leading-tight font-bold tracking-tight sm:text-4xl short:text-2xl">Hold a bank card against the screen</h2>
        <p className="mx-auto mt-3 max-w-[48ch] text-lg short:mt-1 short:max-w-none short:text-base">
          Make this one exactly {cut ? "as wide as yours" : "the same size"}. Any bank card, driver’s license or ID card will do, because
          they all have the same size.
        </p>
      </div>
      <div
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        className="relative shrink-0 cursor-ew-resize touch-none overflow-hidden bg-limbus shadow-[0_18px_40px_-18px_rgb(16_37_44/0.7)]"
        style={{
          width: size,
          height: Math.min(length, room),
          borderRadius: `${radius}px ${radius}px ${cut ? "0 0" : `${radius}px ${radius}px`}`,
          maskImage: cut ? "linear-gradient(#000 60%, transparent)" : undefined,
        }}
      >
        <div className="absolute inset-x-0 top-0" style={{ height: length }}>
          <img
            src="/eye/iris-1024.webp"
            alt=""
            draggable={false}
            className={`pointer-events-none absolute max-w-none rounded-full opacity-90 ${upright ? "-right-[38%] -bottom-[12%] w-[120%]" : "-right-[14%] -bottom-[45%] w-[78%]"}`}
          />
          <span aria-hidden="true" className={`absolute h-[15%] w-[13%] rounded-[14%] bg-[linear-gradient(120deg,#d9c58d,#a98f4d)] ${upright ? "top-[12%] left-[12%] h-[10%] w-[20%]" : "top-[36%] left-[9%]"}`} />
        </div>
      </div>
      <label className="grid w-full max-w-md gap-2">
        <span className="sr-only">Card size</span>
        <input
          type="range"
          min={smallest}
          max={largest}
          step={0.5}
          value={size}
          onChange={(event) => setChosen(Number(event.target.value))}
          className="h-8 w-full cursor-pointer accent-limbus"
        />
      </label>
      <button type="button" autoFocus data-main className="button bg-limbus text-white hover:bg-iris" onClick={() => onDone((size * dpr) / across)}>
        {cut ? "It’s the same width" : "It’s the same size"}
      </button>
    </div>
  );
}
