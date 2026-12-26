import { spotsFor } from "@/lib/sight/field";

/** The spots one eye is tested at, with the ones it missed. The cross is where it looks. */
export function FieldPicture({ eye = "right", missed = [], className = "", labels }: { eye?: "right" | "left"; missed?: readonly (readonly [number, number])[]; className?: string; labels?: boolean }) {
  const lost = new Set(missed.map(String));
  const nerve = eye === "right" ? 15.5 : -15.5;
  return (
    <svg viewBox="-25 -20 50 40" role="img" aria-label={labels ? `${missed.length} of 42 spots missed` : "Dots around a cross"} className={className}>
      <path d="M-24 0H24M0 -19V19" stroke="currentColor" strokeWidth="0.15" opacity="0.4" />
      <ellipse cx={nerve} cy="1.5" rx="2.6" ry="3.6" fill="none" stroke="currentColor" strokeWidth="0.3" strokeDasharray="0.8 0.7" opacity="0.7" />
      {spotsFor(eye).map((spot) =>
        lost.has(String(spot)) ? (
          <rect key={String(spot)} x={spot[0] - 1.7} y={-spot[1] - 1.7} width="3.4" height="3.4" fill="#a8201a" className="[print-color-adjust:exact]" />
        ) : (
          <circle key={String(spot)} cx={spot[0]} cy={-spot[1]} r="0.75" fill="currentColor" />
        ),
      )}
    </svg>
  );
}
