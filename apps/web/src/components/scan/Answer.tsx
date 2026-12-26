"use client";

import Link from "next/link";
import { useState } from "react";
import { makeReport, ReaderError, type Reading } from "@/lib/api";
import { CLASS_NAMES, getConditionByCode, inSentence, percent } from "@/lib/content";
import type { OpenScan } from "./ScanProvider";
import { WhatItRead } from "./WhatItRead";

const REPORT_NAMES: Record<string, string> = {
  CNV: "Wet AMD (CNV)",
  DME: "Diabetic swelling (DME)",
  DRUSEN: "Drusen",
  NORMAL: "Normal",
};

export function Answer({ scan, reading }: { scan: OpenScan; reading: Reading }) {
  const { predicted_class: code, confidence, ood } = reading;
  const name = CLASS_NAMES[code] ?? code;
  const condition = getConditionByCode(code);
  const notOct = ood.reasons.includes("not_a_grayscale_scan");
  const ranked = Object.entries(reading.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <>
      {notOct ? (
        <>
          <h2 className="text-3xl leading-tight font-bold tracking-tight">This doesn’t look like an OCT scan</h2>
          <p className="mt-3 text-lg">
            The model only knows gray, side-on slices of the retina, so ignore its answer here. Photos of the eye and color scans
            won’t work.
          </p>
        </>
      ) : ood.is_ood ? (
        <>
          <h2 className="text-4xl leading-tight font-bold tracking-tight">Not sure</h2>
          <p className="mt-3 text-lg">
            The closest match is {inSentence(name)}, but at {percent(confidence)} that is a guess. It could be a disease the
            model was never taught, or a scan unlike those it learned from. An eye doctor should look at it.
          </p>
        </>
      ) : (
        <>
          <h2 className="text-4xl leading-tight font-bold tracking-tight">{code === "NORMAL" ? "Looks normal" : name}</h2>
          <p className="mt-3 text-lg">
            The model is {percent(confidence)} sure.
            {code === "NORMAL" && " It can still miss early disease, so this is no reason to skip an eye exam."}
          </p>
        </>
      )}

      {scan.sample && (
        <p className="mt-3 text-lg">
          <Verdict truth={scan.sample.truth} code={code} unsure={ood.is_ood} />
        </p>
      )}

      <dl className="mt-7 grid gap-3">
        {ranked.map(([key, share]) => (
          <div key={key} className="grid grid-cols-[1fr_auto] items-baseline gap-x-4">
            <dt>{CLASS_NAMES[key] ?? key}</dt>
            <dd className="font-bold tabular-nums">{share < 0.01 ? "under 1%" : percent(share)}</dd>
            <div aria-hidden="true" className="col-span-2 mt-1 h-2 bg-tear">
              <div className={`h-full ${ood.is_ood ? "bg-iris/60" : "bg-limbus"}`} style={{ width: `${share * 100}%` }} />
            </div>
          </div>
        ))}
      </dl>

      {reading.crop && <WhatItRead scan={scan} crop={reading.crop} />}

      {!ood.is_ood && condition && (
        <div className="mt-8">
          <h3 className="text-xl font-bold">What to do</h3>
          <p className="mt-2">{condition.plain.next}</p>
          <p className="mt-3">
            <Link href={`/atlas#${code.toLowerCase()}`} className="link">
              {code === "NORMAL" ? "What a normal scan looks like" : `More about ${inSentence(name)}`}
            </Link>
          </p>
        </div>
      )}

      <ReportButton scan={scan} reading={reading} />
    </>
  );
}

function Verdict({ truth, code, unsure }: { truth: string; code: string; unsure: boolean }) {
  const label = inSentence(CLASS_NAMES[truth] ?? truth);
  if (!(truth in CLASS_NAMES)) {
    return `This scan is labeled ${label}, which the model has no name for. ${unsure ? "“Not sure” is the best it can do." : "So this answer is wrong."}`;
  }
  if (truth !== code) return `This scan is labeled ${label}, so the model ${unsure ? "was leaning the wrong way" : "got it wrong"}.`;
  return unsure ? `This scan is labeled ${label}, so it was leaning the right way.` : "That matches the scan’s label.";
}

function ReportButton({ scan, reading }: { scan: OpenScan; reading: Reading }) {
  const [state, setState] = useState<"idle" | "busy" | string>("idle");

  async function download() {
    setState("busy");
    try {
      const pdf = await makeReport({
        case_label: scan.name.slice(0, 80),
        predicted_class: REPORT_NAMES[reading.predicted_class] ?? reading.predicted_class,
        confidence: reading.confidence,
        probabilities: Object.fromEntries(Object.entries(reading.probabilities).map(([k, v]) => [REPORT_NAMES[k] ?? k, v])),
        unsure: reading.ood.is_ood,
        model_id: reading.model_id,
      });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(pdf);
      link.download = "retinascope-report.pdf";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
      setState("idle");
    } catch (error) {
      setState(error instanceof ReaderError ? error.message : "The report couldn’t be made. Try again.");
    }
  }

  return (
    <div className="mt-8">
      <button type="button" disabled={state === "busy"} onClick={download} className="button bg-limbus text-white hover:bg-iris">
        {state === "busy" ? "Making the report…" : "Download report"}
      </button>
      {state !== "idle" && state !== "busy" && <p className="mt-2 font-bold text-vessel">{state}</p>}
    </div>
  );
}
