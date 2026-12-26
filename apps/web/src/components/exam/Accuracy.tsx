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
    how: "Everybody’s blind spot sits at nearly the same angle, so the place where a dot vanishes gives your distance away. In the study that introduced this, it was off by 3 centimeters on average. If you turn on the camera, it follows you from there: your eyes look farther apart when you lean in, and the rings resize to match.",
    source: { name: "Li and others, 2020", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC6976612/" },
  },
  {
    what: "Sharpness",
    how: `${SHARPNESS.trials} rings per eye, each drawn pixel by pixel. After every answer the test works out which size would tell it most, and shows that one next.`,
    source: { name: "Bach, 2024", href: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11868300/" },
  },
  {
    what: "Far sight",
    how: "The same rings from two or three meters away, one eye at a time. The camera finds your shoulder and wrist and reads which way you point. Seeing badly from afar is a good sign of short sight. Long sight stays hidden, because your eye can focus harder to make up for it.",
    source: { name: "Kleinstein and others, 2021", href: "https://doi.org/10.1097/OPX.0000000000001630" },
  },
  {
    what: "Glasses power",
    how: "A short-sighted eye sees sharply up to a certain distance and no farther. If yours ends at 50 centimeters, you need about −2.00. A phone app that works this way was tried on 201 eyes and was off by 0.65 on average, while lenses come in steps of 0.25. It’s a hint of what to expect, not a prescription.",
    source: { name: "Luo and others, 2022", href: "https://doi.org/10.1167/tvst.11.2.40" },
  },
  {
    what: "Line check",
    how: "Opticians have used a fan of lines since the 19th century. On a phone, in a study of 460 eyes, two out of three directions came out within 15 degrees of the optometrist’s. You see the fan three times, turned differently, and the result only counts if the dark lines point the same way every time.",
    source: { name: "Su and others, 2025", href: "https://doi.org/10.3389/fbioe.2025.1678800" },
  },
  {
    what: "Reading",
    how: "The print is sized for the distance you sit at, and the clock runs while you read. A web test of this kind matched the version used in clinics in 100 people, some of them with low vision.",
    source: { name: "Labiris and others, 2021", href: "https://doi.org/10.2147/OPTH.S314943" },
  },
  {
    what: "Pinhole",
    how: "A tiny hole lets only a thin beam into your eye, so blur that glasses could fix gets smaller. A review of sight checks for older people warns that the result can mislead, so it only adds to what the sharpness test says.",
    source: { name: "Jessa and others, 2007", href: "https://doi.org/10.1111/j.1475-1313.2007.00525.x" },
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
  {
    what: "Side vision",
    how: "42 places around the center, shown one at a time. An online test of this kind found 86 in 100 eyes with damaged side vision and cleared 98 in 100 healthy ones, in a study of 283 eyes. It was better at finding late damage than early damage. This one is our own and hasn’t been tried on patients.",
    source: { name: "Shen and others, 2026", href: "https://doi.org/10.2147/OPTH.S649252" },
  },
  {
    what: "Bent circle",
    how: "People with wet AMD in one eye took a test like this for the other. It noticed 79 in 100 new cases, but also alarmed almost half of those who were fine. This one waits for a bigger loss before it speaks up, so it alarms fewer people and misses more.",
    source: { name: "Pitrelli Vazquez and others, 2018", href: "https://doi.org/10.1371/journal.pone.0207342" },
  },
  {
    what: "Dry eyes",
    how: "In a study of 292 people, 83 in 100 with dry eyes had to blink within 12.4 seconds. So did half of those without. A short time means little unless your eyes also bother you.",
    source: { name: "Inomata and others, 2018", href: "https://doi.org/10.1038/s41598-018-31814-7" },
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
            Most of these tests have been tried on patients in one form or another. Ours are new versions, checked only on simulated
            people so far. Take a surprising result as a reason to test again, and then to have your eyes examined.
          </p>
          <p className="mt-4 text-lg">
            It can’t look inside your eye. A clean result doesn’t rule out glaucoma, early drusen or a small retinal tear. It isn’t a medical device and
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
