"use client";

import { useEffect, useRef, useState } from "react";
import { SHARPNESS } from "@/lib/sight/plan";
import { snellen } from "@/lib/sight/screen";
import { dice, examine, somebody } from "@/lib/sight/simulate";
import { startSearch } from "@/lib/sight/threshold";

const PEOPLE = 300;
const PER_FRAME = 2;
/** The plot runs from logMAR -0.4 to 1.1 on both sides. A chart line is 0.1. */
const [LOW, HIGH, LINE] = [-0.4, 1.1, 0.1];
const TICKS = [-0.2, 0, 0.3, 0.6, 0.9];
const [LEFT, SIZE, BOTTOM] = [58, 420, 50];
const across = (level: number) => LEFT + (SIZE * (level - LOW)) / (HIGH - LOW);
const up = (level: number) => SIZE - (SIZE * (level - LOW)) / (HIGH - LOW);

const HOW: { what: string; how: string; source: { name: string; href: string } }[] = [
  {
    what: "Your distance",
    how: "Everybody’s blind spot sits at nearly the same angle, so the place where a dot vanishes gives your distance away. In the study that introduced this, it was off by 3 centimeters on average.",
    source: { name: "Li and others, 2020", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC6976612/" },
  },
  {
    what: "Sharpness",
    how: `${SHARPNESS.trials} rings per eye, each drawn pixel by pixel. After every answer the test works out which size would tell it most, and shows that one next.`,
    source: { name: "Bach, 2024", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11868300/" },
  },
  {
    what: "Contrast",
    how: "Screens can’t draw the faintest rings evenly. Each pixel rounds up or down at random instead, and your eye averages them into the exact shade.",
    source: { name: "Allard and Faubert, 2008", href: "https://link.springer.com/article/10.3758/BRM.40.3.735" },
  },
  {
    what: "Color",
    how: "The tints follow the lines along which people who lack one kind of cone can’t tell colors apart. The limits for normal color vision were measured on adults of all ages.",
    source: { name: "Paramei and Oakley, 2014", href: "https://hira.hope.ac.uk/id/eprint/494/" },
  },
  {
    what: "Center of sight",
    how: "The grid doctors hand out, with squares one degree wide from where you sit. Even on paper it catches only about two in three cases of wet AMD.",
    source: { name: "Review in JAMA Ophthalmology, 2023", href: "https://pubmed.ncbi.nlm.nih.gov/36795396/" },
  },
];

interface Outcome {
  real: number;
  measured: number;
}

/** Runs the real sharpness test on simulated people, in the visitor's browser, a few with every frame. */
function useSimulation() {
  const figure = useRef<HTMLElement>(null);
  const [outcomes, setOutcomes] = useState<Outcome[]>([]);

  useEffect(() => {
    if (!figure.current) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const roll = dice(2026);
    const found: Outcome[] = [];
    let frame = 0;

    function step() {
      for (let i = 0; i < PER_FRAME && found.length < PEOPLE; i++) {
        const real = -0.2 + 1.1 * roll();
        const search = startSearch({ ...SHARPNESS, floor: SHARPNESS.min });
        found.push({ real, measured: examine(search, somebody(real, roll), SHARPNESS.choices, roll).value });
      }
      const finished = found.length === PEOPLE;
      if (!still || finished) setOutcomes([...found]);
      if (!finished) frame = requestAnimationFrame(step);
    }

    const watcher = new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame);
      if (entry.isIntersecting && found.length < PEOPLE) frame = requestAnimationFrame(step);
    });
    watcher.observe(figure.current);
    return () => {
      cancelAnimationFrame(frame);
      watcher.disconnect();
    };
  }, []);

  return { figure, outcomes };
}

const isOff = ({ real, measured }: Outcome) => Math.abs(measured - real) > LINE;

export function Accuracy() {
  const { figure, outcomes } = useSimulation();
  const close = outcomes.filter((outcome) => !isOff(outcome)).length;

  return (
    <section aria-labelledby="accuracy-title" className="bg-white px-6 py-16 sm:px-10 lg:px-14 lg:py-24 print:hidden">
      <div className="grid items-start gap-x-16 gap-y-10 lg:grid-cols-2">
        <div className="max-w-[56ch]">
          <h2 id="accuracy-title" className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">
            How far to trust it
          </h2>
          <p className="mt-5 text-lg">
            We test the test on people who don’t exist. Each dot is a simulated person whose true sight we know, going through the same
            code that tests you. It’s running in your browser now.
          </p>
          <p className="mt-6 text-lg">
            Real people also lean in, squint and sit under lamps. When eye doctors in Cambridge, England, compared another web test with
            their own on{" "}
            <a href="https://doi.org/10.1038/s41433-021-01760-2" className="link">
              120 patients
            </a>
            , 95 in 100 results agreed to within about two lines. Expect that here at best.
          </p>
          <p className="mt-4 text-lg">
            It tests your sight at the distance you sit. To test far sight, put the screen 3 meters away, type that distance, and have
            somebody press the answers you call out.
          </p>
          <p className="mt-4 text-lg">
            It can’t look inside your eye, so it can’t find glaucoma, early drusen or a small retinal tear. It isn’t a medical device and
            doesn’t replace an eye exam.
          </p>
        </div>
        <figure ref={figure}>
          <p className="mb-5 text-3xl leading-tight font-bold tracking-tight tabular-nums">
            {close} of {outcomes.length} within one chart line
          </p>
          <svg viewBox={`0 0 ${LEFT + SIZE + 8} ${SIZE + BOTTOM}`} role="img" aria-label={`Measured against true sight for ${PEOPLE} simulated people. The dots follow the diagonal closely.`} className="w-full max-w-xl text-[13px]">
            <path
              d={`M${across(LOW)} ${up(LOW + LINE)}L${across(HIGH - LINE)} ${up(HIGH)}H${across(HIGH)}V${up(HIGH - LINE)}L${across(LOW + LINE)} ${up(LOW)}H${across(LOW)}Z`}
              fill="#dbe4e7"
            />
            <path d={`M${across(LOW)} 0V${SIZE}H${across(HIGH)}`} fill="none" stroke="#10252c" />
            {TICKS.map((tick) => (
              <g key={tick} fill="#10252c">
                <text x={across(tick)} y={SIZE + 19} textAnchor="middle">
                  {snellen(tick).feet}
                </text>
                <text x={LEFT - 8} y={up(tick) + 4} textAnchor="end">
                  {snellen(tick).feet}
                </text>
              </g>
            ))}
            {outcomes.map((outcome, i) => (
              <circle key={i} cx={across(outcome.real)} cy={up(outcome.measured)} r="4" fill={isOff(outcome) ? "#a8201a" : "#38625f"} stroke="#fff" strokeWidth="1" className="exam-dot">
                <title>{`True ${snellen(outcome.real).feet}, measured ${snellen(outcome.measured).feet}`}</title>
              </circle>
            ))}
            <text x={across((LOW + HIGH) / 2)} y={SIZE + 42} textAnchor="middle" fill="#10252c">
              True sight
            </text>
            <text x={LEFT + 10} y="16" fill="#10252c">
              What the test said
            </text>
          </svg>
          <figcaption className="mt-3 text-base">Inside the band, the test was right to within one line. Red dots are outside it.</figcaption>
        </figure>
      </div>

      <h3 className="mt-20 text-3xl font-bold tracking-tight">How each part measures</h3>
      <dl className="mt-6">
        {HOW.map(({ what, how, source }) => (
          <div key={what} className="grid gap-x-10 gap-y-1 border-t border-limbus/20 py-5 lg:grid-cols-[14rem_1fr_16rem]">
            <dt className="text-xl font-bold">{what}</dt>
            <dd className="max-w-[68ch]">{how}</dd>
            <dd className="lg:text-right">
              <a href={source.href} className="link">
                {source.name}
              </a>
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
