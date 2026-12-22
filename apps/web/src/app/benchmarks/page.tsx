import type { Metadata } from "next";
import Link from "next/link";
import { PageTitle } from "@/components/layout/PageTitle";
import { AnswerTable } from "@/components/results/AnswerTable";
import { Outcomes } from "@/components/results/Outcomes";
import { Wall } from "@/components/results/Wall";
import scans from "@/data/scans.json";
import { inSentence, percent } from "@/lib/content";
import { ANSWERS, findingName, MISSED, tally, TESTS, UPLOAD_TESTS } from "@/lib/results";

export const metadata: Metadata = {
  title: "Eye test | RetinaScope AI",
  description: "How the model did on 5,000 scans it had never seen, from three brands of scanner, including every disease it missed.",
};

const DRUSEN = ANSWERS.indexOf("DRUSEN");
const NORMAL = ANSWERS.indexOf("NORMAL");
const whole = (n: number) => n.toLocaleString("en-US");
const unsureOf = (row: number[]) => `${row[ANSWERS.length]} of ${row.reduce((sum, n) => sum + n, 0)} such scans`;

export default function EyeTestPage() {
  const total = TESTS.reduce((sum, test) => sum + test.current.scans, 0);
  const people = TESTS.reduce((sum, test) => sum + (test.patients ?? 0), 0);
  const [, optovue, zeiss] = TESTS.map((test) => test.current.answers[ANSWERS.length]);
  const shown = MISSED.filter((miss) => miss.src);
  const hidden = MISSED.length - shown.length;

  return (
    <>
      <PageTitle title="Eye test">
        The model read {whole(total)} scans it had never seen, from three brands of scanner. Here is everything it said, mistakes
        included. Point at any scan to look closer.
      </PageTitle>
      <Wall />

      <Part title="Healthy or not?" intro="The first question is whether anything is wrong. When the model is less than 80% sure, it says so instead of guessing.">
        <Outcomes />
      </Part>

      <Part
        title="Which disease?"
        intro={`Rows are the diagnoses that came with each scan, columns are what the model said. It only knows four answers, so for any other disease the best it can say is “not sure”. It said so for ${unsureOf(optovue)} on the Optovue scanner, but only ${unsureOf(zeiss)} on the Zeiss. The last row holds labels that overlap an answer without matching it, such as “suspected wet AMD” or “diabetic retinopathy”, so nobody can mark them.`}
      >
        <AnswerTable />
      </Part>

      <Part
        title="Rough treatment"
        intro="Real uploads are screenshots, crops and squashed copies. So 220 drusen scans and 110 healthy ones were mistreated in 15 ways and read again. Below each: how many drusen it then called normal."
      >
        <ul className="grid grid-cols-2 gap-x-5 gap-y-9 md:grid-cols-3 lg:grid-cols-4">
          {UPLOAD_TESTS.map(({ name, current }) => {
            const row = current.answers[DRUSEN];
            return (
              <li key={name}>
                <img
                  src={scans.uploads[name as keyof typeof scans.uploads]}
                  alt=""
                  loading="lazy"
                  className="aspect-[4/3] w-full bg-limbus object-contain p-3"
                />
                <p className="mt-3 leading-tight font-bold">{name}</p>
                <p className="mt-1">
                  {row[NORMAL]} of {row.reduce((sum, n) => sum + n, 0)} missed
                </p>
              </li>
            );
          })}
        </ul>
      </Part>

      <Part
        title="The ones it missed"
        intro={`These scans of sick eyes were called normal, with confidence. ${
          hidden > 0 ? `${hidden} more were Zeiss scans, which we can’t show.` : ""
        }`}
      >
        <ul className="grid gap-x-8 gap-y-12 md:grid-cols-2">
          {shown.map((miss) => (
            <li key={miss.src}>
              <img
                src={miss.src as string}
                alt={`OCT scan labeled ${inSentence(findingName(miss.truth))}`}
                loading="lazy"
                className="aspect-[2.3] w-full bg-pupil object-contain"
              />
              <p className="mt-3 text-xl font-bold">{findingName(miss.truth)}</p>
              <p>Called normal, {percent(miss.confidence)} sure</p>
            </li>
          ))}
        </ul>
      </Part>

      <Part
        title="Better than the last one?"
        intro="On the scanner brand both models learned from, they name diseases about equally well. The difference is how often a sick eye gets waved through."
      >
        <div className="-mx-6 overflow-x-auto px-6 sm:mx-0 sm:px-0">
          <table className="w-full min-w-[38rem] text-left tabular-nums">
            <thead>
              <tr className="border-b-2 border-limbus align-bottom">
                <th scope="col" className="py-3 pr-4" />
                <th scope="col" colSpan={2} className="py-3 pr-4 leading-tight">
                  Scans of sick eyes called normal
                </th>
                <th scope="col" colSpan={2} className="py-3 leading-tight">
                  First guess named the right disease
                </th>
              </tr>
              <tr className="border-b border-limbus/25 text-base text-limbus/75">
                <th scope="col" className="py-2 pr-4 font-normal">
                  Scanner
                </th>
                {["Last model", "This model", "Last model", "This model"].map((label, i) => (
                  <th key={i} scope="col" className="py-2 pr-4 font-normal">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {TESTS.map((test) => {
                const [before, now] = [tally(test.previous), tally(test.current)];
                return (
                  <tr key={test.id} className="border-b border-limbus/25">
                    <th scope="row" className="py-4 pr-4">
                      {test.scanner.replace(" scanner", "")}
                    </th>
                    <td className="pr-4">{before.sickMissed}</td>
                    <td className="pr-4 font-bold">
                      {now.sickMissed} <span className="font-normal text-limbus/75">of {whole(now.sick)}</span>
                    </td>
                    <td className="pr-4">{percent(test.previous.first_guess_right / before.named, 1)}</td>
                    <td className="font-bold">{percent(test.current.first_guess_right / now.named, 1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-6 max-w-[64ch] text-limbus/75">
          The last model’s own warnings count as “not sure”. On the Zeiss scanner only healthy scans carry a label the model could
          match.
        </p>
      </Part>

      <Part title="How we tested" intro="">
        <ul className="grid max-w-[68ch] list-disc gap-3 pl-5 text-lg">
          <li>No person appears in both training and testing. Scans were split by patient, not by picture.</li>
          <li>
            The Heidelberg and Optovue scans come from {whole(people)} people. The Zeiss collection doesn’t say how many people it shows.
          </li>
          <li>The 80% limit and the choice of model were settled on a separate set of scans before these were scored.</li>
          <li>The diagnoses are the ones published with each collection. Some of them are arguable, and a few are probably wrong.</li>
          <li>These are public research collections. The model has never been tested in a clinic.</li>
          <li>
            One command recalculates every number on this page: <code className="rounded-xs bg-tear px-1.5 py-0.5 text-base">python -m ml.report_card</code>
          </li>
        </ul>
        <p className="mt-8 text-lg">
          <Link href="/research" className="link">
            How the model works
          </Link>
        </p>
      </Part>
    </>
  );
}

function Part({ title, intro, children }: { title: string; intro: string; children: React.ReactNode }) {
  return (
    <section className="mx-6 border-t-2 border-limbus py-16 first-of-type:border-t-0 sm:mx-10 lg:mx-14 lg:py-20">
      <h2 className="text-4xl leading-[1.05] font-bold tracking-tight">{title}</h2>
      {intro && <p className="mt-4 max-w-[64ch] text-lg">{intro}</p>}
      <div className="mt-10">{children}</div>
    </section>
  );
}
