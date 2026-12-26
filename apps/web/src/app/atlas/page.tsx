import type { Metadata } from "next";
import { PageTitle } from "@/components/layout/PageTitle";
import { RetinaBlock } from "@/components/retina/RetinaBlock";
import { PinnedScan } from "@/components/scan/PinnedScan";
import { CLASS_NAMES, CONDITIONS, percent, type ClinicalCondition } from "@/lib/content";
import { ANSWERS, FINDINGS, TESTS } from "@/lib/results";
import { CONDITION_SCANS } from "@/lib/scans";

export const metadata: Metadata = {
  title: "Conditions | RetinaScope AI",
  description: "What eight eye conditions look like on a real OCT scan, what people notice, and what usually happens next.",
};

const NAMES: Record<string, string> = {
  ...CLASS_NAMES,
  NORMAL: "A healthy retina",
  MH: "Macular hole",
  CSR: "Central serous retinopathy",
  ERM: "Epiretinal membrane",
  RVO: "Retinal vein occlusion",
};

/** Where each unnamed disease appears in the test collections. */
const UNNAMED: Record<string, string[]> = {
  MH: ["octdl:VID:MH", "octid:MH"],
  CSR: ["octid:CSR"],
  ERM: ["octdl:ERM:ERM"],
  RVO: ["octdl:RVO:ME", "octdl:RVO:DRIL"],
};

/** The test collections have no central serous scan we may show, so this one comes from Wikimedia Commons. */
const CENTRAL_SEROUS = "/scans/central-serous.webp";

const NORMAL = ANSWERS.indexOf("NORMAL");
const UNSURE = ANSWERS.length;

/** What the model told people about unseen scans of this condition, added up over the test collections. */
function told(code: string): number[] {
  const own = ANSWERS.indexOf(code);
  const rows =
    own >= 0
      ? TESTS.map((test) => test.current.answers[own])
      : UNNAMED[code].map((key) => FINDINGS[key].answers.reduce((total, row) => total.map((n, i) => n + row[i])));
  return rows.reduce((total, row) => total.map((n, i) => n + row[i]));
}

function Record({ code }: { code: string }) {
  const answers = told(code);
  const scans = answers.reduce((total, n) => total + n, 0);
  const unsure = answers[UNSURE];
  const named = ANSWERS.includes(code);
  const count = scans.toLocaleString("en-US");
  if (named) {
    const right = answers[ANSWERS.indexOf(code)];
    return (
      <>
        On {count} unseen scans it was right {percent(right / scans)} of the time and not sure {percent(unsure / scans)} of the time.
        {code !== "NORMAL" && ` It called ${answers[NORMAL]} of them normal.`}
      </>
    );
  }
  const misnamed = scans - unsure - answers[NORMAL];
  return (
    <>
      It has no name for this. On {count} unseen scans it said “not sure” {unsure} times, gave the name of another disease {misnamed}{" "}
      times and called {answers[NORMAL]} normal.
    </>
  );
}

export default function ConditionsPage() {
  const named = CONDITIONS.filter((condition) => ANSWERS.includes(condition.code));
  const unnamed = CONDITIONS.filter((condition) => !ANSWERS.includes(condition.code));
  return (
    <>
      <PageTitle title="Conditions">
        Eight things a scan of the macula can show. The scans are real, the diagnoses come from the collections they belong to, and
        the notes pinned on them are ours.
      </PageTitle>
      <RetinaBlock />
      <nav aria-label="Conditions on this page" className="grid gap-12 bg-pupil px-6 py-12 text-white sm:px-10 lg:px-14">
        <Jump title="The model can name" conditions={named} />
        <Jump title="It was never taught" conditions={unnamed} />
      </nav>
      {[...named, ...unnamed].map((condition) => (
        <Condition key={condition.code} condition={condition} />
      ))}
    </>
  );
}

function Jump({ title, conditions }: { title: string; conditions: ClinicalCondition[] }) {
  return (
    <div>
      <p className="text-white/75">{title}</p>
      <ul className="mt-3 grid grid-cols-2 gap-x-4 gap-y-7 lg:grid-cols-4">
        {conditions.map(({ code }) => (
          <li key={code}>
            <a href={`#${code.toLowerCase()}`} className="group block">
              <img
                src={CONDITION_SCANS[code]?.view ?? CENTRAL_SEROUS}
                alt=""
                className="aspect-[2.3] w-full object-cover opacity-85 outline-1 outline-white/25 transition group-hover:opacity-100 group-hover:outline-2 group-hover:outline-white"
              />
              <span className="mt-2 block text-lg leading-tight font-bold underline-offset-4 group-hover:underline">{NAMES[code]}</span>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Condition({ condition: { code, name, plain } }: { condition: ClinicalCondition }) {
  const scan = CONDITION_SCANS[code];
  const title = NAMES[code];
  return (
    <section id={code.toLowerCase()} aria-labelledby={`${code}-title`} className="grid border-t border-white/15 lg:grid-cols-[1.5fr_1fr]">
      <div className="flex items-center bg-pupil px-6 py-14 text-white sm:px-10 lg:min-h-[80svh]">
        {scan ? (
          <PinnedScan scan={scan} />
        ) : (
          <img
            src={CENTRAL_SEROUS}
            alt="False-color OCT scan of central serous retinopathy: a wide, dark pocket of fluid lies under the lifted retina"
            loading="lazy"
            className="w-full"
          />
        )}
      </div>
      <div className="px-6 py-14 sm:px-10 lg:self-center lg:px-14">
        <h2 id={`${code}-title`} className="text-4xl leading-[1.05] font-bold tracking-tight">
          {title}
        </h2>
        {name.toLowerCase() !== title.toLowerCase() && code !== "NORMAL" && (
          <p className="mt-2 text-limbus/75">{code === "DRUSEN" ? "Early or intermediate macular degeneration" : `Doctors call it ${name.toLowerCase()}`}</p>
        )}
        <p className="mt-5 text-xl leading-snug">{plain.what}</p>
        <dl className="mt-7 grid gap-5">
          <div>
            <dt className="font-bold">What you’d notice</dt>
            <dd className="mt-1">{plain.notice}</dd>
          </div>
          <div>
            <dt className="font-bold">What to do</dt>
            <dd className="mt-1">{plain.next}</dd>
          </div>
          <div>
            <dt className="font-bold">How the model does</dt>
            <dd className="mt-1">
              <Record code={code} />
            </dd>
          </div>
        </dl>
      </div>
    </section>
  );
}
