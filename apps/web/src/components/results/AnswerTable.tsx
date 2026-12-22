"use client";

import { useState } from "react";
import { CLASS_NAMES, percent } from "@/lib/content";
import { ANSWERS, TESTS } from "@/lib/results";

const TOLD = [...ANSWERS.map((code) => CLASS_NAMES[code]), "Not sure"];
const LABELED = [...ANSWERS.map((code) => CLASS_NAMES[code]), "Another disease", "Can’t be marked"];

/** Every answer on one scanner: a row per diagnosis, a column per answer, shaded by its share of the row. */
export function AnswerTable() {
  const [chosen, setChosen] = useState(0);
  const { answers } = TESTS[chosen].current;
  return (
    <div>
      <fieldset className="flex flex-wrap gap-2">
        <legend className="sr-only">Scanner</legend>
        {TESTS.map((test, i) => (
          <label
            key={test.id}
            className="button cursor-pointer bg-tear hover:bg-white has-checked:bg-limbus has-checked:text-white has-focus-visible:outline-3 has-focus-visible:outline-offset-3"
          >
            <input type="radio" name="scanner" className="sr-only" checked={i === chosen} onChange={() => setChosen(i)} />
            {test.scanner}
          </label>
        ))}
      </fieldset>
      {/* relative: without it the hidden words in the table widen the whole page on a phone */}
      <div className="relative -mx-6 mt-8 overflow-x-auto px-6 sm:mx-0 sm:px-0">
        <table className="w-full min-w-[40rem] table-fixed border-separate border-spacing-0.5 text-left tabular-nums">
          <caption className="sr-only">Answers on the {TESTS[chosen].scanner}, by diagnosis</caption>
          <thead>
            <tr>
              <th scope="col" className="w-[26%] py-2 pr-4 align-bottom font-normal text-limbus/75">
                Labeled
              </th>
              {TOLD.map((name) => (
                <th key={name} scope="col" className="px-3 py-2 align-bottom leading-tight">
                  <span className="sr-only">Told </span>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {LABELED.map((name, row) => {
              const total = answers[row].reduce((sum, n) => sum + n, 0);
              return total === 0 ? null : (
                <tr key={name}>
                  <th scope="row" className="py-2 pr-4 leading-tight">
                    {name}
                    <span className="block text-base font-normal text-limbus/75">{total.toLocaleString("en-US")} scans</span>
                  </th>
                  {answers[row].map((n, column) => {
                    const share = n / total;
                    return (
                      <td
                        key={TOLD[column]}
                        title={`${percent(share, 1)} of these ${total.toLocaleString("en-US")} scans`}
                        className={`h-14 px-3 ${share > 0.45 ? "font-bold text-white" : ""}`}
                        style={{ background: `color-mix(in oklab, var(--color-iris) ${Math.round(100 * Math.sqrt(share))}%, var(--color-tear))` }}
                      >
                        {n.toLocaleString("en-US")}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
