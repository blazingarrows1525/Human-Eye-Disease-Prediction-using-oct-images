import Link from "next/link";
import type { ReactNode } from "react";
import { advise, hasAstigmatism, pinholeHelps, SHORT_STARE, type EyeResults, type GridAnswer, type Reason, type Results, type Urgency } from "@/lib/sight/advice";
import { MANY_MISSED, type FieldAnswer } from "@/lib/sight/field";
import type { Focus } from "@/lib/sight/focus";
import { axisOf } from "@/lib/sight/lines";
import { FADING, judgeBent, type Finding } from "@/lib/sight/plan";
import { printSize, type ReadingAnswer } from "@/lib/sight/reading";
import { finestLogMar, snellen, type Setup } from "@/lib/sight/screen";
import type { Threshold } from "@/lib/sight/threshold";
import { Diary } from "./Diary";
import { FieldPicture } from "./FieldPicture";
import { GridPicture } from "./GridTest";
import { addFor, diopters, NO_POWER, PowerByTest, Powers } from "./Powers";
import { GRAY } from "./RingTest";
import type { Eye, TestName } from "./tests";
import { WhereToGo } from "./WhereToGo";

const REASONS: Record<Reason, string> = {
  "half-missing":
    "Both of your eyes missed dots on the same side. That can come from a stroke. If it’s new, or you also have a weak arm, a crooked smile or trouble speaking, call an ambulance now.",
  "bent-lines":
    "You saw lines that bend, blur or vanish. When that is new it can mean wet AMD or swelling in the retina, and treatment works best early. If a doctor already knows about it, tell them if it has changed.",
  gaps: "At least one eye missed many dots to the side. Glaucoma can do that, and what it takes doesn’t come back. Take the test once more on another day, and if dots are missing in the same places, get a proper visual field test.",
  "bent-circle": "You needed a clear dent to tell a bent circle from a round one. The macula can lose that before letters blur, so ask for a look at your retina.",
  "not-sharp": "At least one eye wasn’t sharp from any distance we tried, or reads less than the 20/40 line. New glasses often fix that, and an exam finds out when they won’t.",
  uneven: "One of your eyes sees clearly better than the other. That is worth a check, even if both feel fine together.",
  faint: "You need more contrast than most people to make out a shape. Cataracts, glaucoma and diabetes can do that.",
  "weak-blue":
    "Blue tints were hard for you to see. People are hardly ever born that way, but cataracts, glaucoma and diabetes can do it. So can a night light filter. Make sure that’s off and take the color test again before you book.",
  "very-short-sighted":
    "You seem to be very short-sighted. Glasses fix the blur, but behind it is a long eye, and its retina tears and thins more easily. Have it looked at once a year, and the same day if you see flashes, new specks or a shadow.",
  "short-sighted": "You see sharply up close and blurry across the room. That is short sight, and glasses fix it.",
  "long-sighted": "At least one eye seems to need plus power. You may see far things well and still get tired eyes or headaches from close work, and glasses fix that.",
  astigmatism: "At least one eye bends light unevenly, so lines in one direction blur. That is astigmatism, and glasses correct it.",
  "pinhole-helps": "Through the pinhole you saw better. So most of your blur comes from focus, and the right glasses should take it away.",
  "reading-glasses": "Your eyes no longer focus as close as a book is held. That happens to nearly everybody from their mid-40s on, and reading glasses fix it.",
};

const TITLES: Record<Urgency, string> = {
  now: "Call an eye doctor today",
  soon: "Book an eye exam",
  glasses: "You probably need glasses",
  routine: "Nothing stood out",
};

const COLORS = [
  { axis: "protan", name: "Red-sensing cones", swatch: "#b8584f" },
  { axis: "deutan", name: "Green-sensing cones", swatch: "#5f8a4e" },
  { axis: "tritan", name: "Blue-sensing cones", swatch: "#5a72b5" },
] as const;
const COLOR_ANSWERS: Record<Finding, string> = { normal: "Normal", unclear: "Too close to call", weak: "Weak" };

interface ReportProps {
  results: Results;
  setup: Setup;
  onAgain: () => void;
  onMove: () => void;
}

export function Report({ results, setup, onAgain, onMove }: ReportProps) {
  const { urgency, reasons } = advise(results);
  const { right, left, contrast, color, dry } = results;
  const has = (test: keyof EyeResults) => Boolean(right[test] || left[test]);
  const power = (test: TestName, eye: Eye) => <PowerByTest power={results[eye].powers?.[test]} />;
  const eyes = (show: (results: EyeResults, eye: Eye) => ReactNode) => (
    <div className="grid gap-12 sm:grid-cols-2">
      {(["left", "right"] as const).map((eye) => (
        <div key={eye}>
          <h3 className="text-xl">{eye === "left" ? "Left eye" : "Right eye"}</h3>
          {show(results[eye], eye) || <p className="mt-1 text-3xl font-bold tracking-tight">Not tested</p>}
        </div>
      ))}
    </div>
  );

  return (
    <article>
      <header className={`px-6 pt-14 pb-14 sm:px-10 lg:px-14 lg:pt-20 ${urgency === "now" ? "bg-vessel text-white" : "bg-limbus text-white"} print:bg-white print:py-8 print:text-black`}>
        <h1 data-verdict tabIndex={-1} className="chart-title text-[length:min(3rem,9vw)] leading-none sm:text-6xl">
          {TITLES[urgency]}
        </h1>
        <div className="mt-8 grid max-w-[62ch] gap-4 text-xl leading-snug">
          {reasons.map((reason) => (
            <p key={reason}>{REASONS[reason]}</p>
          ))}
          {(urgency === "routine" || urgency === "glasses") && (
            <p>
              {urgency === "routine" ? "That’s a good sign, not an all-clear. " : "These tests aren’t an all-clear for the rest of the eye. "}
              Early drusen, glaucoma and diabetic damage often change nothing you’d notice, so keep going to your regular eye exams.
            </p>
          )}
        </div>
        <div className="mt-8 flex flex-wrap gap-3 print:hidden">
          <a href="#tests" className="button bg-white text-limbus hover:bg-tear">
            Take another test
          </a>
          <button type="button" className="button border-2 border-white/60 hover:bg-white/15" onClick={() => window.print()}>
            Print or save
          </button>
          <button type="button" className="link px-3" onClick={onAgain}>
            Start over
          </button>
          <button type="button" className="link px-3" onClick={onMove}>
            I moved, measure my screen again
          </button>
        </div>
      </header>

      <div className="grid gap-20 px-6 py-16 sm:px-10 lg:px-14 lg:py-24 print:gap-12 print:py-4">
        {has("focus") && <Powers results={results} />}
        {has("near") && (
          <Part
            title="Sharpness"
            text={`Tested from ${Math.round(setup.distance / 10)} centimeters. 20/20 is typical, and the second number grows as sight gets weaker. This is your sight at that distance: if you’re short-sighted, far things can still be blurry.`}
          >
            {eyes(
              ({ near }, eye) =>
                near && (
                  <>
                    <Chart found={near} finest={finestLogMar(setup.distance, setup.pixelsPerMm)} letters={CHARTS[eye]} />
                    {power("sharpness", eye)}
                  </>
                ),
            )}
          </Part>
        )}
        {has("far") && (
          <Part title="Far sight" text="From across the room. This is the number people mean when they speak of 20/20 vision, and the one that counts on the road.">
            {eyes(
              ({ far }, eye) =>
                far && (
                  <>
                    <Sharp found={far} />
                    {power("far", eye)}
                  </>
                ),
            )}
          </Part>
        )}
        {has("lines") && (
          <Part title="Astigmatism" text="The eye bends light more in one direction than in another. Most people have a little, and up to about half a diopter rarely matters.">
            {eyes(
              (eye, name) =>
                eye.lines && (
                  <>
                    {eye.lines.cylinder && eye.lines.direction !== null ? (
                      <Answer
                        title={hasAstigmatism(eye) ? `${diopters(eye.lines.cylinder.value)} at ${axisOf(eye.lines.direction)}°` : "Too little to matter"}
                        text={`Lines near ${eye.lines.direction} degrees stood out in every round. The strength is most likely between ${diopters(Math.min(0, eye.lines.cylinder.high))} and ${diopters(eye.lines.cylinder.low)} diopters.`}
                      />
                    ) : (
                      <Answer title="No clear sign" text="No line stood out every time, so astigmatism of a diopter or more is unlikely." />
                    )}
                    {power("lines", name)}
                  </>
                ),
            )}
          </Part>
        )}
        {(right.powers?.close || left.powers?.close) && (
          <Part title="Close focus" text="Babies focus on the tip of their nose. By 50, most people need a book at arm’s length or reading glasses. Those work on top of the power for far sight.">
            {eyes(
              ({ focus, powers }, eye) =>
                focus &&
                powers?.close && (
                  <>
                    <Answer
                      title={nearest(focus)}
                      text={closeText(focus)}
                    />
                    {power("close", eye)}
                  </>
                ),
            )}
          </Part>
        )}
        {has("pinhole") && (
          <Part title="Pinhole" text="A tiny hole lets only straight light through, so the eye needn’t focus. What gets sharp that way, glasses can make sharp.">
            {eyes(
              (eye, name) =>
                eye.pinhole &&
                eye.near && (
                  <>
                    <Answer
                      title={pinholeHelps(eye) ? "It helped" : "It didn’t help"}
                      text={`${snellen(eye.near.value).feet} without the hole, ${snellen(eye.pinhole.value).feet} through it.`}
                    />
                    {power("pinhole", name)}
                  </>
                ),
            )}
          </Part>
        )}
        {has("reading") && (
          <Part title="Reading" text="One eye at a time, from where you sat. People who read easily with both eyes manage 150 to 250 standard words a minute out loud.">
            {eyes(
              ({ reading }, eye) =>
                reading && (
                  <>
                    <Reading found={reading} />
                    {power("reading", eye)}
                  </>
                ),
            )}
          </Part>
        )}
        {contrast && (
          <Part title="Contrast" text={`On the letter chart doctors use for this, a score of 2 is normal and less than 1.5 points to a problem. Screens differ, so read yours as a rough guide. ${NO_POWER}`}>
            <Fading found={contrast} />
          </Part>
        )}
        {color && (
          <Part title="Color" text={`About 1 in 12 men and 1 in 200 women are born with weak red or green vision, which is harmless. Colors that fade later in life, blue above all, are a reason to see a doctor. ${NO_POWER}`}>
            <dl className="grid gap-8 sm:grid-cols-3">
              {COLORS.map(({ axis, name, swatch }) => (
                <div key={axis}>
                  <span aria-hidden="true" className="block h-3 w-full [print-color-adjust:exact]" style={{ background: swatch }} />
                  <dt className="mt-4">{name}</dt>
                  <dd className="text-3xl font-bold tracking-tight">{COLOR_ANSWERS[color[axis]]}</dd>
                </div>
              ))}
            </dl>
          </Part>
        )}
        {has("grid") && (
          <Part title="Center of sight" text={`A grid at home misses about one in three cases of wet AMD, so straight lines don’t rule it out. Test each eye again every week if you’ve been told you have drusen. ${NO_POWER}`}>
            {eyes(({ grid }) => grid && <Grid answer={grid} />)}
            <p className="mt-8">
              <Link href="/atlas#cnv" className="link">
                What wet AMD looks like in a scan
              </Link>
            </p>
          </Part>
        )}
        {has("field") && (
          <Part
            title="Side vision"
            text={`Red squares are spots where you missed a dot twice, seen through your own eyes. The dashed oval is your blind spot. Up to ${MANY_MISSED - 1} misses are common in healthy eyes. The test finds clear damage better than early damage. ${NO_POWER}`}
          >
            {eyes(({ field }, eye) => field && <Field answer={field} eye={eye} />)}
          </Part>
        )}
        {has("bent") && (
          <Part title="Bent circle" text={`Healthy eyes notice a circle that swings in and out by less than a hundredth of its size. Swelling under the macula makes that harder. ${NO_POWER}`}>
            {eyes(({ bent }) => bent && <Bent found={bent} />)}
          </Part>
        )}
        {dry && (
          <Part title="Dry eyes" text={`In a study of an app that timed it, people with dry eyes had to blink after 10 seconds on average, and others after 24. ${NO_POWER}`}>
            <Answer
              title={`${dry.seconds.toFixed(0)} seconds`}
              text={
                dry.seconds <= SHORT_STARE && dry.complaints
                  ? "You blinked early and your eyes bother you often, so they may be dry. Look away from the screen more, blink fully, and ask a pharmacist for artificial tears. See a doctor if it goes on for weeks."
                  : dry.seconds <= SHORT_STARE
                    ? "You blinked early, but nothing bothers you. Half the people without dry eyes do that too, so it means little on its own."
                    : dry.complaints
                      ? "You kept your eyes open for long enough. If your eyes still bother you often, tell a doctor, because there are other causes."
                      : "You kept your eyes open for long enough, and nothing bothers you."
              }
            />
          </Part>
        )}
        <div className="print:hidden">
          <Diary results={results} />
        </div>
        <WhereToGo />
      </div>
    </article>
  );
}

export function Part({ title, text, children }: { title: string; text: string; children: ReactNode }) {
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

function Answer({ title, text }: { title: string; text: string }) {
  return (
    <>
      <p className="mt-1 text-4xl leading-tight font-bold tracking-tight">{title}</p>
      <p className="mt-2 max-w-[46ch]">{text}</p>
    </>
  );
}

const CHARTS: Record<Eye, string[]> = {
  left: ["DNCZR", "KSOVH", "RZNDC", "VHKSO", "CORZN", "SDKHV", "ZVNOC", "HRSDK", "NOCVZ"],
  right: ["HVZDS", "NCRKO", "OSVHN", "DZKRC", "SNHOV", "KCDZR", "RHOSN", "VKZCD", "ODSNH"],
};

/** A line of the chart, and how sure it is. */
function Sharp({ found, limit = Math.round(10 * found.value) / 10 }: { found: Threshold; limit?: number }) {
  let verdict = `Most likely between ${snellen(found.low).feet} and ${snellen(found.high).feet}.`;
  if (found.beyondRange) verdict = "Even the largest rings were mostly guesses, so there is no result.";
  else if (found.beyondScreen) verdict = "This is the smallest ring your screen can draw from there. Sit farther away to test sharper sight.";
  return (
    <>
      <p className="mt-1 text-5xl font-bold tracking-tight">
        {found.beyondRange ? "Not measured" : snellen(limit).feet}{" "}
        {!found.beyondRange && (
          <span className="mt-1 block text-xl font-normal tracking-normal">
            {found.beyondScreen && "or better, "}
            {snellen(limit).meters} in meters
          </span>
        )}
      </p>
      <p className="mt-2 max-w-[36ch] text-base">{verdict}</p>
    </>
  );
}

/** An eye chart as this eye sees it: crisp down to its limit, blurred after that. */
function Chart({ found, finest, letters }: { found: Threshold; finest: number; letters: string[] }) {
  const limit = Math.round(10 * Math.max(found.value, found.beyondScreen ? finest : -0.3)) / 10;
  const first = Math.min(1.4, Math.max(0.5, limit + 0.3));
  const rows = letters.map((text, i) => ({ text, level: Math.round(10 * first - i) / 10 })).filter((row) => row.level >= -0.3);
  return (
    <>
      <Sharp found={found} limit={limit} />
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
                <span className={`text-sm tabular-nums ${level === limit ? "border-b-2 border-vessel font-bold" : "text-limbus/75"}`}>{snellen(level).feet}</span>
              </div>
            );
          })}
        </div>
      )}
    </>
  );
}

function closeText(focus: Focus): string {
  const add = addFor(focus);
  if (focus.reading) return `That is too far for a book. Reading glasses would add about ${diopters(add)}.`;
  if (add) return `Near enough for a book. With glasses for far sight on, though, reading would take about ${diopters(add)} more.`;
  return "Near enough for a book, so this eye needs no reading glasses.";
}

/** The closest distance at which this eye still sees sharply. */
function nearest({ glasses, focusing }: Focus): string {
  const centimeters = 100 / Math.max(0.1, focusing - glasses);
  if (centimeters < 15) return "Closer than 15 centimeters";
  if (centimeters > 100) return "Beyond a meter";
  return `From ${Math.round(centimeters / 5) * 5} centimeters on`;
}

function Reading({ found: { speed, smallest, comfortable } }: { found: ReadingAnswer }) {
  return (
    <dl className="grid gap-6">
      {[
        speed === null
          ? { name: "Reading speed", value: "–", note: "Too fast to have read the sentences to the end. Read them out loud next time." }
          : { name: "Reading speed", value: `${speed}`, note: "standard words a minute" },
        { name: "Smallest print", value: snellen(smallest).feet, note: `as large as ${printSize(smallest).name}, held at 40 centimeters` },
        ...(comfortable === null
          ? []
          : [{ name: "Easy print", value: snellen(comfortable).feet, note: `as large as ${printSize(comfortable).name}. Below this you slow down.` }]),
      ].map(({ name, value, note }) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>
            <span className="mt-1 block text-4xl font-bold tracking-tight tabular-nums">{value}</span>
            <span className="mt-1 block max-w-[36ch] text-base">{note}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

const FADES = [0, -0.4, -0.8, -1.2, -1.6, -2, -2.4];

function Fading({ found }: { found: Threshold }) {
  if (found.beyondRange) return <Answer title="Not measured" text="Even the black rings were mostly guesses, so there is no result." />;
  const level = Math.max(FADING.min, Math.min(0, found.value));
  const share = 100 * 10 ** level;
  return (
    <div>
      <p className="text-5xl font-bold tracking-tight">{(-level).toFixed(1)}</p>
      <p className="mt-2 max-w-[46ch] text-base">You could still place a ring only {share < 10 ? share.toFixed(1) : Math.round(share)}% darker than what’s behind it.</p>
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

function Grid({ answer }: { answer: GridAnswer }) {
  return (
    <>
      <p className="mt-1 text-3xl leading-tight font-bold tracking-tight">{answer.straight ? "All lines straight" : "Lines bent or missing"}</p>
      <GridPicture half={10} cell={14} marks={answer.marks} className="mt-6 h-auto max-w-full" />
    </>
  );
}

const TRUST: Record<FieldAnswer["trust"], string> = {
  good: "",
  clicks: "You often clicked when there was no dot, so this result can’t be trusted. Take it again and click only when you’re sure.",
  uncovered: "You saw dots in your blind spot, so the other eye was probably open or you looked around. Take it again.",
};

function Field({ answer, eye }: { answer: FieldAnswer; eye: Eye }) {
  const count = answer.missed.length;
  return (
    <>
      <p className="mt-1 text-3xl leading-tight font-bold tracking-tight">{answer.trust === "good" ? `${count} of 42 spots missed` : "Not reliable"}</p>
      <FieldPicture eye={eye} missed={answer.missed} labels className="mt-6 w-full max-w-md bg-white" />
      <p className="mt-3 max-w-[44ch] text-base">
        {TRUST[answer.trust] || (count >= MANY_MISSED ? "That is more than healthy eyes usually miss." : "That is normal.")}
      </p>
    </>
  );
}

const BENT_ANSWERS: Record<Finding, { title: string; text: string }> = {
  normal: { title: "Normal", text: "You noticed bends as small as healthy eyes do." },
  unclear: { title: "Too close to call", text: "A bit weaker than healthy eyes. Take it again when you’re rested." },
  weak: { title: "Weaker than usual", text: "You needed much larger bends than healthy eyes do. Blur from missing glasses can cause that too." },
};

function Bent({ found }: { found: Threshold }) {
  return <Answer {...BENT_ANSWERS[judgeBent(found)]} />;
}
