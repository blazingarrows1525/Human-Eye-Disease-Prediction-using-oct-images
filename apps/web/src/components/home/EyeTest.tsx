import Link from "next/link";
import { LensChart } from "../exam/LensChart";
import { minutes, POWER } from "../exam/tests";

const ROWS = [
  { text: "HOW", wide: 0.2, tall: 0.115 },
  { text: "SHARP ARE", wide: 0.115, tall: 0.062 },
  { text: "YOUR OWN EYES", wide: 0.07, tall: 0.036 },
  { text: "TAKE THE TEST AND FIND OUT", wide: 0.038, tall: 0.018 },
  { text: "THIS TIME WITHOUT THE LENS", wide: 0.022, tall: 0.0112 },
];
const PLACE = { wide: { x: 0.33, y: 0.5 }, tall: { x: 0.5, y: 0.31 } };

/** The way from the home page to the eye test. */
export function EyeTest() {
  return (
    <section aria-labelledby="eye-test-title" className="relative h-[92svh] min-h-[34rem] overflow-hidden bg-pupil short:min-h-80 text-white">
      <LensChart rows={ROWS} place={PLACE} className="absolute inset-0" />
      <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-24 bg-linear-to-b from-pupil to-transparent" />
      <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 bottom-0 h-24 bg-linear-to-t from-pupil to-transparent" />
      <div className="pointer-events-none relative flex h-full max-w-md flex-col items-start justify-end gap-6 px-6 pb-12 sm:px-10 lg:pr-14 beside:ml-auto beside:max-w-[max(30vw,22rem)] beside:justify-center beside:pb-0">
        <h2 id="eye-test-title" className="sr-only">
          How sharp are your own eyes?
        </h2>
        <p className="text-xl leading-snug">
          Find the power of each eye in diopters, and look for early signs of trouble. Fifteen tests, from sharpness to side vision. The
          power check takes {minutes(POWER)} minutes, a bank card and some paper.
        </p>
        <Link href="/eye-test" className="button pointer-events-auto bg-white text-limbus hover:bg-tear">
          Take the eye test
        </Link>
      </div>
    </section>
  );
}
