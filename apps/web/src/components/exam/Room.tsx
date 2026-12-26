"use client";

import { useLayoutEffect, useRef, type ReactNode } from "react";
import { CIRCLE_GRAY } from "./BentTest";
import { FIELD_GRAY } from "./FieldTest";
import { GRAY } from "./RingTest";
import type { Stage } from "./tests";

const PAPER = "#eef2f3";
const LIGHTS: Partial<Record<Stage["name"], string>> = {
  sharpness: "#fff",
  far: "#fff",
  glasses: "#fff",
  lens: "#fff",
  tint: "#fff",
  lines: "#fff",
  close: "#fff",
  reading: "#fff",
  pinhole: "#fff",
  contrast: `rgb(${GRAY.code} ${GRAY.code} ${GRAY.code})`,
  color: "#000",
  field: FIELD_GRAY,
  bent: CIRCLE_GRAY,
};
const DARK: Stage["name"][] = ["color", "field"];

interface RoomProps {
  stage: Stage;
  share: number;
  note?: string;
  /** The powers known by now, for each eye. */
  soFar?: string;
  onLeave: () => void;
  children: ReactNode;
}

/** The whole window, with nothing in it but the test. Its light changes with what is tested. */
export function Room({ stage, share, note, soFar, onLeave, children }: RoomProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  // Before the page is painted, and before the dialog is taken off it: only then does closing return the focus.
  useLayoutEffect(() => {
    const element = dialog.current;
    element?.showModal();
    // Opening a dialog focuses its first button, which here would be the way out.
    element?.querySelector<HTMLElement>("[data-main]")?.focus({ preventScroll: true });
    document.documentElement.style.overflow = "hidden";
    return () => {
      document.documentElement.style.overflow = "";
      element?.close();
    };
  }, []);

  return (
    <dialog
      ref={dialog}
      aria-label="Eye test"
      onCancel={(event) => {
        event.preventDefault();
        onLeave();
      }}
      className={`m-0 h-dvh max-h-none w-screen max-w-none overflow-y-auto transition-colors duration-700 ${DARK.includes(stage.name) ? "text-white" : "text-limbus"}`}
      style={{ backgroundColor: LIGHTS[stage.name] ?? PAPER }}
    >
      <div className="flex min-h-full flex-col">
        <div className="relative z-10 flex flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3 sm:px-6">
          <div role="progressbar" aria-label="How far you are" aria-valuenow={Math.round(100 * share)} className="h-1.5 min-w-24 flex-1 bg-current/15">
            <div className="h-full bg-current transition-[width] duration-700" style={{ width: `${100 * share}%` }} />
          </div>
          {soFar && <p className="shrink-0 text-base font-bold tabular-nums">{soFar}</p>}
          {note && <p className="shrink-0 text-base max-sm:hidden">{note}</p>}
          <button type="button" onClick={onLeave} className="link shrink-0 py-1 text-base">
            Leave the test
          </button>
        </div>
        <div className="relative grid flex-1 place-items-center px-4 pt-2 pb-6 sm:px-8">{children}</div>
      </div>
    </dialog>
  );
}
