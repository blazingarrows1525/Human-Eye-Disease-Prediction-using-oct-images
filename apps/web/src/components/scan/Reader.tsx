"use client";

import { useEffect, useState } from "react";
import { wakeReader } from "@/lib/api";
import { Answer } from "./Answer";
import { DropZone } from "./DropZone";
import { Samples } from "./Samples";
import { useScanDesk, type OpenScan } from "./ScanProvider";
import { ScanView } from "./ScanView";

const SLOW_AFTER_MS = 6000;

export function Reader() {
  const { desk, open, clear } = useScanDesk();
  useEffect(wakeReader, []);

  return (
    <div className="lg:grid lg:min-h-[calc(100svh-5rem)] lg:grid-cols-[minmax(0,1fr)_minmax(23rem,30rem)]">
      <section aria-label="Scan" className="flex flex-col bg-pupil px-6 py-8 text-white sm:px-10 lg:px-14">
        {desk.step === "empty" ? (
          <DropZone onFile={open} className="min-h-[50svh] flex-1" />
        ) : (
          <LightTable
            key={desk.scan.url}
            scan={desk.scan}
            reading={desk.step === "reading"}
            heat={desk.step === "read" ? desk.reading.gradcam_overlay_data_url : null}
          />
        )}
        <div className="pt-8">
          <Samples onPick={open} current={desk.step === "empty" ? undefined : desk.scan.sample?.id} />
        </div>
      </section>

      <section aria-label="Result" className="px-6 py-10 sm:px-10">
        <h1 className="chart-title text-4xl">Read a scan</h1>
        <div aria-live="polite" className="mt-6">
          {desk.step === "empty" && (
            <>
              <p className="text-xl leading-snug">
                The model looks for wet AMD, diabetic swelling and drusen in one slice of the retina.
              </p>
              <p className="mt-4">
                When it is less than 80% sure, it says so. It can’t name any other disease, and may give one of these names to
                something it was never taught, such as a macular hole.
              </p>
            </>
          )}
          {desk.step === "reading" && <Waiting key={desk.scan.url} />}
          {desk.step === "read" && <Answer scan={desk.scan} reading={desk.reading} />}
          {desk.step === "failed" && (
            <>
              <h2 className="text-3xl leading-tight font-bold tracking-tight">Not read</h2>
              <p className="mt-3 text-lg">{desk.message}</p>
            </>
          )}
        </div>
        {desk.step !== "empty" && desk.step !== "reading" && (
          <div className="mt-6 flex flex-wrap gap-3">
            {desk.step === "failed" && (
              <button type="button" className="button bg-limbus text-white hover:bg-iris" onClick={() => open(desk.source)}>
                Try again
              </button>
            )}
            <button type="button" className="button bg-tear hover:bg-white" onClick={clear}>
              Open another scan
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

function LightTable({ scan, reading, heat }: { scan: OpenScan; reading: boolean; heat: string | null }) {
  const [amount, setAmount] = useState(75);
  const [undisplayable, setUndisplayable] = useState(false);

  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-5 perspective-[70rem]">
      {undisplayable && !heat ? (
        <p className="max-w-[44ch] text-center text-lg">
          Your browser can’t show this file type, but the reader can. The scan will appear with the answer.
        </p>
      ) : (
        <ScanView
          src={undisplayable && heat ? heat : scan.url}
          alt={scan.sample?.alt ?? "The scan you opened"}
          heat={heat}
          heatAmount={amount / 100}
          reading={reading}
          onUndisplayable={() => setUndisplayable(true)}
        />
      )}
      <div className={`w-full max-w-md ${heat ? "" : "invisible"}`}>
        <label htmlFor="heat" className="flex justify-between gap-4">
          <span>Where the model looked</span>
          <span className="text-white/75">{amount}%</span>
        </label>
        <input
          id="heat"
          type="range"
          min={0}
          max={100}
          value={amount}
          onChange={(event) => setAmount(Number(event.target.value))}
          className="mt-2 w-full accent-[#ffaa00]"
        />
      </div>
    </div>
  );
}

function Waiting() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(timer);
  }, []);
  return (
    <>
      <h2 className="text-3xl leading-tight font-bold tracking-tight">Reading…</h2>
      <p className="mt-3 text-lg">
        {slow ? "The reader was asleep and is waking up. The first scan can take up to a minute." : "This usually takes a few seconds."}
      </p>
    </>
  );
}
