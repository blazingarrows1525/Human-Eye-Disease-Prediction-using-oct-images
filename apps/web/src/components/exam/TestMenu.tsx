"use client";

import { LensCase } from "./case/LensCase";
import { minutes, QUESTIONS, type TestName } from "./tests";

/** All tests, sorted by what people want to know. */
export function TestMenu({ onPick }: { onPick: (tests: TestName[]) => void }) {
  return (
    <section id="tests" aria-label="All tests" className="print:hidden">
      <LensCase onPick={(test) => onPick([test])} />
      <div className="grid gap-x-16 gap-y-16 px-6 py-16 sm:px-10 lg:grid-cols-2 lg:px-14 lg:py-24">
        {QUESTIONS.map(({ title, text, tests }) => {
          const names = tests.map(({ name }) => name);
          return (
            <div key={title}>
              <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{title}</h2>
              <p className="mt-4 max-w-[52ch] text-lg">{text}</p>
              <button type="button" className="button mt-6 bg-limbus text-white hover:bg-iris" onClick={() => onPick(names)}>
                Take all {names.length}, {minutes(names)} minutes
              </button>
              <ul className="mt-10">
                {tests.map((test) => (
                  <li key={test.name} className="border-t border-limbus/20">
                    <button type="button" onClick={() => onPick([test.name])} className="group grid w-full cursor-pointer grid-cols-[1fr_auto] gap-x-6 gap-y-1 py-5 text-left hover:bg-tear">
                      <span className="text-2xl font-bold tracking-tight group-hover:underline">{test.title}</span>
                      <span className="self-center tabular-nums">{test.minutes} min</span>
                      <span className="col-span-2 max-w-[60ch]">{test.text}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </section>
  );
}
