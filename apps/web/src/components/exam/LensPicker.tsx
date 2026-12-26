"use client";

import { useId, useState } from "react";

const [WEAKEST, STRONGEST] = [0.75, 4];

interface LensPickerProps {
  /** Whether the test makes sense without reading glasses, too. */
  needed: boolean;
  /** Hands over the power on the label, or 0 when there are no reading glasses at hand. */
  onPick: (power: number) => void;
}

/** Asks for the number on a pair of reading glasses. */
export function LensPicker({ needed, onPick }: LensPickerProps) {
  const [typed, setTyped] = useState("2.50");
  const id = useId();
  const power = Number(typed);
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (power >= WEAKEST && power <= STRONGEST) onPick(power);
      }}
    >
      <label className="flex flex-wrap items-baseline gap-x-3 text-xl">
        They say <span aria-hidden="true" className="-mr-2 text-5xl font-bold">+</span>
        <input
          type="number"
          required
          inputMode="decimal"
          min={WEAKEST}
          max={STRONGEST}
          step={0.25}
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          aria-label="The number on the reading glasses"
          aria-describedby={id}
          className="w-[4.4ch] border-b-4 border-limbus bg-transparent text-5xl font-bold tracking-tight tabular-nums outline-none focus-visible:border-vessel"
        />
      </label>
      <p id={id} className="mt-2 max-w-[46ch] text-base">
        The number is on the inside of a temple or on a sticker. From +2.00 to +3.00 works best, and both lenses must have the same power.
      </p>
      <div className="mt-6 flex flex-wrap gap-3">
        <button type="submit" data-main className="button bg-limbus text-white hover:bg-iris">
          I have them on
        </button>
        <button type="button" className="button bg-tear hover:brightness-94" onClick={() => onPick(0)}>
          {needed ? "I have none, skip it" : "I have none"}
        </button>
      </div>
    </form>
  );
}
