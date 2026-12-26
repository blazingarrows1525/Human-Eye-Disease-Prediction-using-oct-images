import { hasAstigmatism, type EyeResults, type Results } from "@/lib/sight/advice";
import { MOST_PLUS, STRONGEST, type Focus, type Power } from "@/lib/sight/focus";
import { axisOf, prescription } from "@/lib/sight/lines";
import { TESTS, type Eye } from "./tests";

/** Opticians write powers in quarter steps, with a sign. */
export const diopters = (power: number) => {
  const quarter = Math.round(4 * power) / 4;
  return quarter === 0 ? "0" : `${quarter < 0 ? "−" : "+"}${Math.abs(quarter).toFixed(2)}`;
};

/** With a range wider than this, in diopters, the best guess is only about right. */
const ROUGH = 3;
export const isRough = ({ low, high }: Power) => high - low > ROUGH;
/** And with one wider than this, a best guess would only mislead. */
const VAGUE = 5;
export const isVague = ({ low, high }: Power) => high - low > VAGUE;

/** The power, or else the limits that were found. */
function inWords(power: Power): string {
  const { glasses, low, high } = power;
  if (!isVague(power)) return isRough(power) ? `about ${diopters(glasses)}` : diopters(glasses);
  if (low !== STRONGEST && high !== MOST_PLUS) return `${diopters(high)}\u00a0to ${diopters(low)}`;
  if (low !== STRONGEST) return `${diopters(low)} or\u00a0weaker`;
  if (high < 0) return `${diopters(high)} or\u00a0stronger`;
  return "unclear";
}

/** Which powers fit the answers, in words. */
function span(power: Power): string {
  const { low, high } = power;
  if (low === STRONGEST && high === MOST_PLUS) return "The answers fit any power.";
  if (low === STRONGEST) return `Anything from ${diopters(high)} to stronger minus powers fits.`;
  if (high === MOST_PLUS && low > 0) return `Anything from ${diopters(low)} to stronger plus powers fits.`;
  if (high === MOST_PLUS) return isVague(power) ? "Plus powers fit too." : `Anything weaker than ${diopters(low)} fits, plus powers too.`;
  return `Most likely between ${diopters(high)} and ${diopters(low)}.`;
}

/** Reading glasses start at this power. Anything less isn't worth wearing. */
const LEAST_ADD = 0.75;
/** What reading takes on top of the power for far sight, or 0 when the eye manages on its own. */
export const addFor = ({ reading, add }: Focus) => (reading || add.value >= LEAST_ADD ? add.value : 0);

/** What one test says about the power of one eye. */
export function PowerByTest({ power }: { power?: Power }) {
  if (!power) return null;
  return (
    <p className="mt-4 max-w-[40ch] border-l-4 border-iris pl-4">
      Power by this test: <strong className="tabular-nums">{inWords(power)}</strong>. {span(power)}
    </p>
  );
}

const KINDS = { "short-sighted": "Short-sighted", "long-sighted": "Long-sighted", fine: "Far things look sharp without glasses", unclear: "Too close to call" };
const nameOf = (eye: Eye) => (eye === "left" ? "Left eye" : "Right eye");

/** The power of each eye: all tests together, and what each of them said on its own. */
export function Powers({ results }: { results: Results }) {
  const eyes = (["left", "right"] as const).filter((eye) => results[eye].focus);
  const all = eyes.flatMap((eye) => [results[eye].focus!, ...Object.values(results[eye].powers ?? {})]).filter((power) => !isVague(power));
  // The same scale for both eyes, just wide enough for every best guess.
  const from = Math.max(STRONGEST, Math.floor(Math.min(...all.map(({ glasses }) => glasses), -1)) - 2);
  const to = Math.min(MOST_PLUS, Math.ceil(Math.max(...all.map(({ glasses }) => glasses), 0)) + 2);

  return (
    <section className="grid gap-12">
      <div className="max-w-[62ch]">
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">{results.worn ? "What your glasses are missing" : "The power of your eyes"}</h2>
        <p className="mt-4 text-lg">
          {results.worn
            ? "You kept your glasses or contacts on, so these powers come on top of them. Zero means they are right for you."
            : "In diopters, the way it would stand on a prescription. Minus is for short sight and plus for long sight."}{" "}
          It’s an estimate. In studies, phone tests that work this way were mostly within half a diopter to one diopter of the optician. Let one
          measure you before you order glasses.
        </p>
      </div>
      <div className="grid gap-x-16 gap-y-14 lg:grid-cols-2">
        {eyes.map((eye) => (
          <EyePower key={eye} eye={eye} found={results[eye]} scale={[from, to]} />
        ))}
      </div>
      <Slip results={results} />
    </section>
  );
}

function EyePower({ eye, found, scale }: { eye: Eye; found: EyeResults; scale: [number, number] }) {
  const { focus, powers = {} } = found;
  if (!focus) return null;
  const rows = TESTS.filter(({ name }) => powers[name]).map(({ name, title }) => ({ name, title, power: powers[name] }));
  return (
    <div>
      <h3 className="text-xl">{nameOf(eye)}</h3>
      <p className={`mt-1 leading-none font-bold tracking-tight tabular-nums ${isVague(focus) ? "text-4xl" : "text-7xl"}`}>
        {isVague(focus) ? (
          inWords(focus)
        ) : (
          <>
            {isRough(focus) && <span className="text-3xl">about </span>}
            {diopters(focus.glasses)}
          </>
        )}
      </p>
      <p className="mt-3 max-w-[42ch] text-lg">
        <strong>{KINDS[focus.distance]}.</strong> {span(focus)}
        {isVague(focus)
          ? ` ${powers.lens ? "More tests" : powers.glasses ? "The borrowed lens test" : "The glasses power and borrowed lens tests"} can narrow it down.`
          : focus.distance === "fine" && focus.high === MOST_PLUS && " The borrowed lens test can tell whether a plus power hides behind that."}
      </p>
      <table className="mt-7 w-full">
        <caption className="pb-2 text-left text-base">
          What each test said. A bar without a dot means that test fits many powers on its own. Go by the red one.
        </caption>
        <thead className="sr-only">
          <tr>
            <th>Test</th>
            <th>Range</th>
            <th>Power</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, title, power }) => (
            <Row key={name} title={title} power={power} scale={scale} />
          ))}
          <Row title="All together" power={focus} scale={scale} total />
        </tbody>
        <tfoot aria-hidden="true">
          <tr>
            <td />
            <td className="pt-1">
              <div className="relative h-5 text-sm tabular-nums">
                {ticks(scale).map((tick) => (
                  <span key={tick} className="absolute -translate-x-1/2" style={{ left: `${share(tick, scale)}%` }}>
                    {tick === 0 ? "0" : `${tick < 0 ? "−" : "+"}${Math.abs(tick)}`}
                  </span>
                ))}
              </div>
            </td>
            <td />
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

const share = (power: number, [from, to]: [number, number]) => (100 * (Math.min(to, Math.max(from, power)) - from)) / (to - from);
function ticks([from, to]: [number, number]) {
  const step = to - from > 5 ? 2 : 1;
  return Array.from({ length: to - from + 1 }, (_, i) => from + i).filter((n) => n % step === 0);
}

/** A best guess on a line, and all the powers that would fit as well. */
function Row({ title, power, scale, total }: { title: string; power: Power; scale: [number, number]; total?: boolean }) {
  const [start, end] = [share(power.low, scale), share(power.high, scale)];
  return (
    <tr className={total ? "font-bold" : ""}>
      <th scope="row" className={`w-0 py-1.5 pr-4 text-left whitespace-nowrap ${total ? "" : "font-normal"}`}>
        {title}
      </th>
      <td className="py-1.5">
        <div className="relative h-6 [print-color-adjust:exact]">
          {ticks(scale).map((tick) => (
            <span key={tick} className={`absolute inset-y-[-6px] w-px ${tick === 0 ? "bg-limbus/50" : "bg-limbus/12"}`} style={{ left: `${share(tick, scale)}%` }} />
          ))}
          <span className={`absolute top-1/2 h-1.5 -translate-y-1/2 rounded-full ${total ? "bg-vessel/35" : "bg-iris/30"}`} style={{ left: `${start}%`, width: `${end - start}%` }} />
          {!isVague(power) && (
            <span
              className={`absolute top-1/2 size-3.5 -translate-1/2 rounded-full border-2 ${total ? "border-vessel bg-vessel" : isRough(power) ? "border-iris bg-sclera" : "border-iris bg-iris"}`}
              style={{ left: `${share(power.glasses, scale)}%` }}
            />
          )}
        </div>
      </td>
      <td className="w-0 py-1.5 pl-4 text-right leading-tight tabular-nums sm:whitespace-nowrap">
        {inWords(power)}
        <span className="sr-only">. {span(power)}</span>
      </td>
    </tr>
  );
}

/** The estimate in the shorthand opticians use. */
function Slip({ results }: { results: Results }) {
  const eyes = (["right", "left"] as const).filter((eye) => results[eye].focus);
  const uneven = eyes.some((eye) => hasAstigmatism(results[eye]));
  return (
    <div className="max-w-3xl break-inside-avoid">
      <h3 className="text-2xl font-bold tracking-tight">As an optician would write it</h3>
      <table className="mt-4 w-full text-left tabular-nums">
        <thead>
          <tr className="border-b-2 border-limbus align-bottom">
            <th />
            {[
              ["SPH", "the whole lens"],
              ["CYL", "astigmatism"],
              ["AXIS", "its direction"],
              ["ADD", "extra for reading"],
            ].map(([short, long]) => (
              <th key={short} className="py-2 pr-3">
                {short}
                <span className="block text-sm font-normal">{long}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {eyes.map((eye) => {
            const { focus, lines, powers } = results[eye];
            if (!focus) return null;
            const uneven = hasAstigmatism(results[eye]) && lines?.cylinder;
            const { sphere, cylinder } = prescription(focus.glasses, uneven ? uneven.value : null);
            const add = addFor(focus);
            const near = isVague(focus) || !(focus.reading || powers?.close) ? "–" : diopters(add);
            return (
              <tr key={eye} className="border-b border-limbus/20 text-2xl font-bold">
                <th scope="row" className="py-3 pr-3 text-base font-normal">
                  {nameOf(eye)}
                </th>
                <td className="py-3 pr-3">{isVague(focus) ? "–" : diopters(sphere)}</td>
                <td className="py-3 pr-3">{cylinder !== null ? diopters(cylinder) : lines ? "0" : "–"}</td>
                <td className="py-3 pr-3">{uneven && lines.direction !== null ? `${axisOf(lines.direction)}°` : "–"}</td>
                <td className="py-3">{near}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-3 text-base">
        {uneven && "SPH and half of CYL together give about the number above. "}A dash means not measured, or not well enough. This isn’t a
        prescription.
      </p>
    </div>
  );
}

/** For tests that look for something no lens can change. */
export const NO_POWER = "It can’t show a power, because no glasses change what it looks for.";
