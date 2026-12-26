"use client";

import { useEffect, useRef } from "react";
import type { Body } from "@/lib/sight/pose";

/** The camera's picture the way a mirror shows it, with the arms the tracker sees drawn on top. */
export function Mirror({ video, body, className = "" }: { video: HTMLVideoElement; body: Body | null; className?: string }) {
  // A picture of its own: browsers pause a video that is taken off the page, and the tracker's has to keep running.
  const picture = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (picture.current) picture.current.srcObject = video.srcObject;
  }, [video]);

  const shape = video.videoWidth / video.videoHeight || 16 / 9;
  const line = (points: { x: number; y: number }[]) => points.map(({ x, y }) => `${x} ${y}`).join("L");
  return (
    <div aria-hidden="true" className={`relative -scale-x-100 overflow-hidden bg-pupil ${className}`} style={{ aspectRatio: shape }}>
      <video ref={picture} autoPlay muted playsInline className="block h-full w-full object-cover" />
      {body && (
        <svg viewBox={`0 0 ${shape} 1`} className="absolute inset-0 h-full w-full" fill="none" stroke="#fff" strokeWidth="0.018" strokeLinecap="round" strokeLinejoin="round">
          <path d={`M${line([body.left.wrist, body.left.elbow, body.left.shoulder, body.right.shoulder, body.right.elbow, body.right.wrist])}`} />
          {[body.left.wrist, body.right.wrist].map(({ x, y }, i) => (
            <circle key={i} cx={x} cy={y} r="0.025" fill="#a8201a" strokeWidth="0.008" />
          ))}
        </svg>
      )}
    </div>
  );
}
