import type { ReactNode } from "react";
import { SamplePlate } from "./PlatePicture";
import { WarpedGrid } from "./WarpedGrid";

export type TestName = "sharpness" | "contrast" | "color" | "grid";

const TESTS: { name: TestName; title: string; text: string; picture: ReactNode; ground: string }[] = [
  {
    name: "sharpness",
    title: "Sharpness",
    text: "Rings shrink until you can’t find the gap. The result reads like an eye chart’s, 20/20 or 6/6, one eye at a time.",
    picture: <Ring className="exam-shrink text-pupil" />,
    ground: "bg-white",
  },
  {
    name: "contrast",
    title: "Contrast",
    text: "Rings fade into gray. Cataracts, glaucoma and diabetes can dull contrast while the eye chart still looks fine.",
    picture: <Ring className="exam-fade text-[#5d6365]" />,
    ground: "bg-[#bcbcbc]",
  },
  {
    name: "color",
    title: "Color",
    text: "A tinted ring hides among gray dots. Each of the three kinds of cone in your eye gets its own color to find.",
    picture: <SamplePlate className="w-[78%]" />,
    ground: "bg-pupil",
  },
  {
    name: "grid",
    title: "Center of sight",
    text: "A grid of straight lines. If some bend or vanish, the macula may be swollen, which is what this site’s scans show.",
    picture: <WarpedGrid className="w-[82%]" />,
    ground: "bg-white",
  },
];

function Ring({ className }: { className: string }) {
  return (
    <svg viewBox="-3 -3 6 6" aria-hidden="true" className={`w-[62%] ${className}`}>
      <path d="M1.414 -0.5A1.5 1.5 0 1 0 1.414 0.5H2.449A2.5 2.5 0 1 1 2.449 -0.5Z" fill="currentColor" />
    </svg>
  );
}

export function FourTests({ onPick }: { onPick: (test: TestName) => void }) {
  return (
    <section aria-labelledby="tests-title" className="px-6 py-16 sm:px-10 lg:px-14 lg:py-24 print:hidden">
      <h2 id="tests-title" className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
        Or take just one
      </h2>
      <ul className="mt-10 grid gap-x-6 gap-y-12 sm:grid-cols-2 xl:grid-cols-4">
        {TESTS.map((test) => (
          <li key={test.name}>
            <button
              type="button"
              onClick={() => onPick(test.name)}
              aria-label={`Take the ${test.title.toLowerCase()} test`}
              className={`group grid aspect-square w-full cursor-pointer place-items-center overflow-hidden ${test.ground}`}
            >
              <span className="grid w-full place-items-center transition-transform duration-500 group-hover:scale-105">{test.picture}</span>
            </button>
            <h3 className="mt-5 text-2xl font-bold tracking-tight">{test.title}</h3>
            <p className="mt-2 max-w-[42ch]">{test.text}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
