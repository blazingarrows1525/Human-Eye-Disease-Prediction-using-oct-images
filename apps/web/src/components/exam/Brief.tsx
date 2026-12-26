import type { ReactNode } from "react";
import type { Eye } from "./tests";

interface BriefProps {
  title: string;
  picture: ReactNode;
  children: ReactNode;
  /** For dark backgrounds. */
  dark?: boolean;
  /** What to do instead of the plain start button, if anything. */
  actions?: ReactNode;
  onStart: () => void;
}

/** What to do next, in one screen, before each test. */
export function Brief({ title, picture, children, dark, actions, onStart }: BriefProps) {
  return (
    <div className="grid w-full max-w-5xl items-center gap-x-16 gap-y-8 beside:grid-cols-2">
      <div className="grid justify-items-center">{picture}</div>
      <div>
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{title}</h2>
        <div className="mt-5 grid max-w-[46ch] gap-3 text-lg">{children}</div>
        <div className="mt-7 flex flex-wrap gap-3">
          {actions || (
            <button
              type="button"
              autoFocus
              data-main
              onClick={onStart}
              className={`button ${dark ? "bg-white text-limbus hover:bg-tear" : "bg-limbus text-white hover:bg-iris"}`}
            >
              Start
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** Both eyes as a mirror shows them, with a paddle over the one to cover. */
export function EyesPicture({ covered, glasses }: { covered?: Eye; glasses?: boolean }) {
  return (
    <div aria-hidden="true" className="relative mb-[24%] grid w-full max-w-md grid-cols-2 gap-5 beside:mb-[14%]">
      {(["left", "right"] as const).map((eye) => (
        <div key={eye} className="relative aspect-square">
          <img src="/eye/iris-1024.webp" alt="" className={`h-full w-full rounded-full ${eye === "right" ? "-scale-x-100" : ""}`} />
          {eye === covered && (
            <div className="exam-paddle absolute inset-[-7%]">
              <div className="h-full w-full rounded-full bg-limbus shadow-[inset_0_6px_14px_rgb(255_255_255/0.16),0_16px_30px_-12px_rgb(0_0_0/0.6)]" />
              <div className="absolute top-[94%] left-[43%] h-[42%] w-[14%] rounded-b-full bg-limbus" />
            </div>
          )}
        </div>
      ))}
      {glasses && (
        <svg viewBox="0 0 440 210" className="absolute inset-0 h-full w-full overflow-visible" fill="none" stroke="#a8201a" strokeWidth="12">
          <circle cx="105" cy="105" r="118" fill="#fff" fillOpacity="0.12" />
          <circle cx="335" cy="105" r="118" fill="#fff" fillOpacity="0.12" />
          <path d="M196 60q24 -22 48 0M-12 90l-26 -14M452 90l26 -14" strokeLinecap="round" />
        </svg>
      )}
    </div>
  );
}
