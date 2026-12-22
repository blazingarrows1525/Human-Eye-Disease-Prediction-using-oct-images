"use client";

import { useState } from "react";
import type { SiteScan } from "@/lib/scans";
import { ScanPins } from "./Pin";
import { ScanView } from "./ScanView";

/** One of the site's scans, with our notes pinned to it and the model's heat map a click away. */
export function PinnedScan({ scan }: { scan: SiteScan }) {
  const [heat, setHeat] = useState(false);
  return (
    <div className="grid w-full justify-items-center gap-6">
      <ScanView
        src={scan.view}
        alt={scan.alt}
        aspect={scan.width / scan.height}
        heat={scan.heat}
        heatAmount={heat ? 1 : 0}
        className="[--scan-height:58svh]"
      >
        {!heat && <ScanPins pins={scan.pins} />}
      </ScanView>
      <button type="button" aria-pressed={heat} onClick={() => setHeat(!heat)} className="button bg-white/15 text-white hover:bg-white/25">
        {heat ? "Hide the heat map" : "Where did the model look?"}
      </button>
    </div>
  );
}
