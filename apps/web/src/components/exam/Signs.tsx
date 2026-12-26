"use client";

import { useEffect, useRef, useState } from "react";

const SIGNS = [
  "You suddenly see much less, or nothing, with one or both eyes",
  "A curtain or shadow moves over part of your sight",
  "Flashes of light, or many new floating specks",
  "A red eye that hurts, or that can’t stand light",
  "You suddenly see double",
  "Something hit your eye or splashed into it",
];

/** Some things can't wait for a test. */
export function Signs({ onDone, onLeave }: { onDone: () => void; onLeave: () => void }) {
  const [urgent, setUrgent] = useState(false);
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (urgent) title.current?.focus({ preventScroll: true });
  }, [urgent]);

  if (urgent) {
    return (
      <div className="max-w-2xl">
        <h2 ref={title} tabIndex={-1} className="text-4xl leading-[1.05] font-bold tracking-tight outline-none sm:text-5xl">
          Have your eyes looked at today
        </h2>
        <div className="mt-5 grid max-w-[54ch] gap-3 text-lg">
          <p>
            Go to an eye hospital or an emergency room now. Some causes, like a detached retina or a blocked blood vessel, can take
            your sight for good within hours or days, and a test on a screen can’t rule them out.
          </p>
          <p>After a splash, first rinse your eye with clean water for at least 15 minutes.</p>
        </div>
        <div className="mt-7 flex flex-wrap gap-3">
          <button type="button" className="button bg-vessel text-white hover:bg-limbus" onClick={onLeave}>
            Leave the test
          </button>
          <button type="button" className="button bg-tear hover:brightness-94" onClick={onDone}>
            A doctor already checked it, go on
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-3xl">
      <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">Is any of this new?</h2>
      <ul className="mt-7 grid gap-x-10 gap-y-3 text-lg sm:grid-cols-2">
        {SIGNS.map((sign) => (
          <li key={sign} className="border-l-4 border-vessel py-1 pl-4">
            {sign}
          </li>
        ))}
      </ul>
      <div className="mt-8 flex flex-wrap gap-3">
        <button type="button" autoFocus data-main className="button bg-limbus text-white hover:bg-iris" onClick={onDone}>
          None of these
        </button>
        <button type="button" className="button bg-tear hover:brightness-94" onClick={() => setUrgent(true)}>
          Yes, at least one
        </button>
      </div>
    </div>
  );
}
