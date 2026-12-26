import type { ReactNode } from "react";

export function Progress({ share, children }: { share: number; children: ReactNode }) {
  return (
    <div className="grid w-64 justify-items-center gap-3 text-center text-base">
      <p>{children}</p>
      <progress value={share} className="h-1.5 w-full appearance-none [&::-moz-progress-bar]:bg-current [&::-webkit-progress-bar]:bg-current/20 [&::-webkit-progress-value]:bg-current [&::-webkit-progress-value]:transition-[inline-size]">
        {Math.round(100 * share)}%
      </progress>
    </div>
  );
}
