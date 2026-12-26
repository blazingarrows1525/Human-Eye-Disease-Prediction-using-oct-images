"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { startGauge } from "@/lib/sight/gauge";
import { closeCamera, openCamera, watchEyes } from "./camera/tracker";

export type GaugeState = "off" | "starting" | "on" | "failed";

/** Lets the camera follow how far away somebody is, starting from a distance they have measured. */
export function useGauge() {
  const [state, setState] = useState<GaugeState>("off");
  const stop = useRef<AbortController>(null);
  const gauge = useRef<ReturnType<typeof startGauge>>(null);

  const end = useCallback(() => {
    stop.current?.abort();
    stop.current = null;
    gauge.current = null;
    setState("off");
  }, []);
  useEffect(() => end, [end]);

  const begin = useCallback(
    async (distance: number) => {
      end();
      const signal = (stop.current = new AbortController()).signal;
      setState("starting");
      try {
        const video = await openCamera();
        if (signal.aborted) return closeCamera(video);
        signal.addEventListener("abort", () => closeCamera(video), { once: true });
        const found = startGauge(distance);
        await watchEyes(video, signal, found.see);
        if (signal.aborted) return;
        gauge.current = found;
        setState("on");
      } catch {
        if (!signal.aborted) {
          end();
          setState("failed");
        }
      }
    },
    [end],
  );

  const now = useCallback(() => gauge.current?.distance(performance.now()) ?? null, []);
  return { state, begin, end, now };
}
