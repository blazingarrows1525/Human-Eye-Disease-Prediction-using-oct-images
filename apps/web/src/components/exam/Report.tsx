import Link from "next/link";
import type { ReactNode } from "react";
import { advise, type GridAnswer, type Reason, type Results } from "@/lib/sight/advice";
import { FADING, type ColorAnswer } from "@/lib/sight/plan";
import { finestLogMar, snellen, type Setup } from "@/lib/sight/screen";
import type { Threshold } from "@/lib/sight/threshold";
import { GridPicture } from "./GridTest";
import { GRAY } from "./RingTest";

const REASONS: Record<Reason, string> = {
  "bent-lines":
    "You saw lines that bend, blur or vanish. When that is new it can mean wet AMD or swelling in the retina, and treatment works best early. If a doctor already knows about it, tell them if it has changed.",
  "not-sharp":
    "At least one eye reads less than the 20/40 line. New glasses often fix that, and an exam finds out when they won’t.",
  uneven: "One of your eyes sees clearly better than the other. That is worth a check, even if both feel fine together.",
  faint: "You need more contrast than most people to make out a shape. Cataracts, glaucoma and diabetes can do that.",
};

const TITLES = { now: "Call an eye doctor today", soon: "Book an eye exam", routine: "Nothing stood out" };

const COLORS = [
  { axis: "protan", name: "Red-sensing cones", swatch: "#b8584f" },
  { axis: "deutan", name: "Green-sensing cones", swatch: "#5f8a4e" },
  { axis: "tritan", name: "Blue-sensing cones", swatch: "#5a72b5" },
] as const;
const COLOR_ANSWERS: Record<ColorAnswer, string> = { normal: "Normal", unclear: "Too close to call", weak: "Weak" };

interface ReportProps {
  results: Results;
  setup: Setup;
  onAgain: () => void;
  onMove: () => void;
}

export function Report({ results, setup, onAgain, onMove }: ReportProps) {
  const { urgency, reasons } = advise(results);
  const finest = finestLogMar(setup.distance, setup.pixelsPerMm);

  return (
    <article>
      <header className={`px-6 pt-14 pb-14 sm:px-10 lg:px-14 lg:pt-20 ${urgency === "now" ? "bg-vessel text-white" : "bg-limbus text-white"} print:bg-white print:py-8 print:text-black`}>
        <h1 data-verdict tabIndex={-1} className="chart-title text-[length:min(3rem,9vw)] leading-none sm:text-6xl">{TITLES[urgency]}</h1>
        <div className="mt-8 grid max-w-[62ch] gap-4 text-xl leading-snug">
          {reasons.map((reason) => (
            <p key={reason}>{REASONS[reason]}</p>
          ))}
          {urgency === "routine" && (
            <p>
              That’s a good sign, not an all-clear. Early drusen, glaucoma and diabetic damage often change nothing you’d notice, so
              keep going to your regular eye exams.
            </p>
          )}
        </div>
        <div className="mt-8 flex flex-wrap gap-3 print:hidden">
          <button type="button" className="button bg-white text-limbus hover:bg-tear" onClick={onAgain}>
            Take all four tests
          </button>
          <button type="button" className="button border-2 border-white/60 hover:bg-white/15" onClick={() => window.print()}>
            Print or save
          </button>
          <button type="button" className="link px-3" onClick={onMove}>
            I moved, measure my screen again
          </button>
        </div>
      </header>

      <div className="grid gap-20 px-6 py-16 sm:px-10 lg:px-14 lg:py-24 print:gap-12 print:py-4">
        {(results.sharpRight || results.sharpLeft) && (
          <Part title="Sharpness" text={`Tested from ${Math.round(setup.distance / 10)} centimeters. 20/20 is typical, and the second number grows as sight gets weaker. This is your sight at that distance: if you’re short-sighted, far things can still be blurry.`}>
            <div className="grid gap-12 sm:grid-cols-2">
              <Chart eye="Left eye" found={results.sharpLeft} finest={finest} letters={["DNCZR", "KSOVH", "RZNDC", "VHKSO", "CORZN", "SDKHV", "ZVNOC", "HRSDK", "NOCVZ"]} />
              <Chart eye="Right eye" found={results.sharpRight} finest={finest} letters={["HVZDS", "NCRKO", "OSVHN", "DZKRC", "SNHOV", "KCDZR", "RHOSN", "VKZCD", "ODSNH"]} />
            </div>
          </Part>
        )}
        {results.contrast && (
          <Part title="Contrast" text="On the letter chart doctors use for this, a score of 2 is normal and less than 1.5 points to a problem. Screens differ, so read yours as a rough guide.">
            <Fading found={results.contrast} />
          </Part>
        )}
        {results.color && (
          <Part
            title="Color"
            text="About 1 in 12 men and 1 in 200 women are born with weak red or green vision, which is harmless. Colors that fade later in life are a reason to see a doctor."
          >
            <dl className="grid gap-8 sm:grid-cols-3">
              {COLORS.map(({ axis, name, swatch }) => (
                <div key={axis}>
                  <span aria-hidden="true" className="block h-3 w-full [print-color-adjust:exact]" style={{ background: swatch }} />
                  <dt className="mt-4">{name}</dt>
                  <dd className="text-3xl font-bold tracking-tight">{COLOR_ANSWERS[results.color![axis]]}</dd>
                </div>
              ))}
            </dl>
          </Part>
        )}
        {(results.gridRight || results.gridLeft) && (
          <Part title="Center of sight" text="A grid at home misses about one in three cases of wet AMD, so straight lines don’t rule it out. Test each eye again every week if you’ve been told you have drusen.">
            <div className="grid gap-12 sm:grid-cols-2">
              <Grid eye="Left eye" answer={results.gridLeft} />
              <Grid eye="Right eye" answer={results.gridRight} />
            </div>
            <p className="mt-8">
              <Link href="/atlas#cnv" className="link">
                What wet AMD looks like in a scan
              </Link>
            </p>
          </Part>
        )}
      </div>
    </article>
  );
}

function Part({ title, text, children }: { title: string; text: string; children: ReactNode }) {
  return (
    <section className="grid gap-x-16 gap-y-8 break-inside-avoid lg:grid-cols-[1fr_2fr]">
      <div>
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight">{title}</h2>
        <p className="mt-4 max-w-[46ch]">{text}</p>
      </div>
      <div>{children}</div>
    </section>
  );
}

/** An eye chart as this eye sees it: crisp down to its limit, blurred after that. */
function Chart({ eye, found, finest, letters }: { eye: string; found?: Threshold; finest: number; letters: string[] }) {
  if (!found) return null;
  const limit = Math.round(10 * Math.max(found.value, found.beyondScreen ? finest : -0.3)) / 10;
  const first = Math.min(1.4, Math.max(0.5, limit + 0.3));
  const rows = letters.map((text, i) => ({ text, level: Math.round(10 * first - i) / 10 })).filter((row) => row.level >= -0.3);

  let verdict = `Most likely between ${snellen(found.low).feet} and ${snellen(found.high).feet}.`;
  if (found.beyondRange) verdict = "Even the largest rings were mostly guesses, so there is no result.";
  else if (found.beyondScreen) verdict = "This is the smallest ring your screen can draw from there. Sit farther away to test sharper sight.";

  return (
    <div>
      <h3 className="text-xl">{eye}</h3>
      <p className="mt-1 text-5xl font-bold tracking-tight">
        {found.beyondRange ? "Not measured" : snellen(limit).feet}{" "}
        {!found.beyondRange && (
          <span className="text-xl font-normal tracking-normal mt-1 block">
            {found.beyondScreen && "or better, "}
            {snellen(limit).meters} in meters
          </span>
        )}
      </p>
      <p className="mt-2 max-w-[36ch] text-base">{verdict}</p>
      {!found.beyondRange && (
        <div aria-hidden="true" className="mt-6 grid gap-[0.55rem] overflow-hidden bg-white px-5 py-7">
          {rows.map(({ text, level }) => {
            const lost = Math.max(0, limit - level);
            return (
              <div key={text} className="grid grid-cols-[1fr_auto] items-center gap-4">
                <span
                  className="chart-text justify-self-center"
                  style={{ fontSize: `${3.4 * 10 ** (level - first)}rem`, filter: lost ? `blur(${0.05 + 0.55 * lost}em)` : undefined, opacity: 1 - lost }}
                >
                  {text}
                </span>
                <span className={`text-sm tabular-nums ${level === limit ? "border-b-2 border-vessel font-bold" : "text-limbus/75"}`}>
                  {snellen(level).feet}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

const FADES = [0, -0.4, -0.8, -1.2, -1.6, -2, -2.4];

function Fading({ found }: { found: Threshold }) {
  if (found.beyondRange) {
    return (
      <div>
        <p className="text-5xl font-bold tracking-tight">Not measured</p>
        <p className="mt-2 max-w-[46ch] text-base">Even the black rings were mostly guesses, so there is no result.</p>
      </div>
    );
  }
  const level = Math.max(FADING.min, Math.min(0, found.value));
  const share = 100 * 10 ** level;
  return (
    <div>
      <p className="text-5xl font-bold tracking-tight">{(-level).toFixed(1)}</p>
      <p className="mt-2 max-w-[46ch] text-base">
        You could still place a ring only {share < 10 ? share.toFixed(1) : Math.round(share)}% darker than what’s behind it.
      </p>
      <div aria-hidden="true" className="relative mt-6 grid grid-cols-7 gap-[2%] px-[3%] py-8 [print-color-adjust:exact]" style={{ background: `rgb(${GRAY.code} ${GRAY.code} ${GRAY.code})` }}>
        {FADES.map((fade, i) => (
          <svg key={fade} viewBox="-3 -3 6 6" style={{ rotate: `${135 * i}deg`, opacity: 10 ** fade }}>
            <path d="M1.414 -0.5A1.5 1.5 0 1 0 1.414 0.5H2.449A2.5 2.5 0 1 1 2.449 -0.5Z" />
          </svg>
        ))}
        <span className="absolute inset-y-0 w-1 bg-vessel" style={{ left: `${3 + (94 * (0.5 - level / 0.4)) / 7}%` }} />
      </div>
      <p className="mt-2 text-base text-limbus/75">The red line is where you lost them.</p>
    </div>
  );
}

function Grid({ eye, answer }: { eye: string; answer?: GridAnswer }) {
  if (!answer) return null;
  return (
    <div>
      <h3 className="text-xl">{eye}</h3>
      <p className="mt-1 text-3xl leading-tight font-bold tracking-tight">{answer.straight ? "All lines straight" : "Lines bent or missing"}</p>
      <GridPicture half={10} cell={14} marks={answer.marks} className="mt-6 h-auto max-w-full" />
    </div>
  );
}
