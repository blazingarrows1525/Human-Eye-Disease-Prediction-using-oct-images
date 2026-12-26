import type { Metadata } from "next";
import Link from "next/link";
import { PageTitle } from "@/components/layout/PageTitle";
import { Steps } from "@/components/steps/Steps";
import scans from "@/data/scans.json";
import { API_BASE_URL, percent } from "@/lib/content";
import { MIN_CONFIDENCE, tally, TESTS } from "@/lib/results";

export const metadata: Metadata = {
  title: "How it works | RetinaScope AI",
  description: "Follow one real scan from upload to answer, and see what the model learned from, what it can’t do and how to use its API.",
};

const REPOSITORY = "https://github.com/blazingarrows1525/Human-Eye-Disease-Prediction-using-oct-images";
const whole = (n: number) => n.toLocaleString("en-US");

/** The share of wrong first guesses that "not sure" keeps from ever being shown. */
function heldBack(): number {
  const [heidelberg] = TESTS;
  const now = tally(heidelberg.current);
  const wrong = now.named - heidelberg.current.first_guess_right;
  return 1 - (now.named - now.right - now.unsure) / wrong;
}

const STEPS = [
  {
    title: "Find the retina",
    text: "People upload screenshots, so the first step looks for the scan inside the picture. Then it cuts away the empty black above and below the retina.",
  },
  {
    title: "Shrink it without squashing it",
    text: "The cut-out is fitted into the size the model reads, with its proportions kept. Drusen are bumps only a few pixels high, and squashing would flatten them.",
  },
  {
    title: "Read it twice",
    text: "Once as it is and once mirrored. A left eye is a mirror image of a right eye, so both readings should agree. The model uses their average.",
  },
  {
    title: "Take it apart",
    text: "A neural network called ConvNeXt, with 49 million adjustable numbers, works through the scan in four stages. The first finds edges and layers. By the last, only the areas that matter are left. These maps are real: six from each stage, made from this very scan.",
  },
  {
    title: "Weigh four answers",
    text: "From the last maps it scores the scan for wet AMD, diabetic swelling, drusen and normal. The four scores always add up to 100%.",
  },
  {
    title: "Speak up, or hold back",
    text: `Below ${percent(MIN_CONFIDENCE)} it answers “not sure”. On unseen Heidelberg scans, that keeps ${percent(heldBack())} of its wrong first guesses from being shown as answers.`,
  },
  {
    title: "Show where it looked",
    text: "The heat map lights up the parts of the scan that pushed the answer up. It’s a way to catch the model looking at the wrong thing, not an outline of the disease.",
  },
];

const SOURCES = [
  { id: "kermany", name: "Kermany et al.", href: "https://data.mendeley.com/datasets/rscbjbr9sj/3", scanner: "Heidelberg Spectralis", license: "CC BY 4.0" },
  { id: "octdl", name: "OCTDL", href: "https://data.mendeley.com/datasets/sncdhf53xc/4", scanner: "Optovue Avanti", license: "CC BY 4.0" },
  { id: "octid", name: "OCTID", href: "https://borealisdata.ca/dataverse/OCTID", scanner: "Zeiss Cirrus", license: "Tested on, not shown here" },
];

export default function HowItWorksPage() {
  const training: Record<string, { scans: number; patients: number } | undefined> = scans.training;
  return (
    <>
      <PageTitle title="How it works">
        Follow one upload from start to answer. The window around it is a mock-up, but the scan is real, and so is everything the
        model says about it.
      </PageTitle>
      <Steps steps={STEPS} />

      <div className="px-6 sm:px-10 lg:px-14">
        <Part title="What it learned from">
          <p className="max-w-[64ch] text-lg">
            Three public collections, each from a different brand of scanner. The third was kept out of training entirely, to see how
            the model copes with a machine it has never met.
          </p>
          <div className="-mx-6 mt-8 overflow-x-auto px-6 sm:mx-0 sm:px-0">
            <table className="w-full min-w-[46rem] text-left tabular-nums">
              <thead>
                <tr className="border-b-2 border-limbus">
                  {["Collection", "Scanner", "Scans it trained on", "Scans it was tested on", "License"].map((label) => (
                    <th key={label} scope="col" className="py-3 pr-6">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {SOURCES.map((source) => {
                  const test = TESTS.find(({ id }) => id === source.id);
                  const learned = training[source.id];
                  return (
                    <tr key={source.id} className="border-b border-limbus/25">
                      <th scope="row" className="py-4 pr-6">
                        <a href={source.href} className="link">
                          {source.name}
                        </a>
                      </th>
                      <td className="pr-6">{source.scanner}</td>
                      <td className="pr-6">{learned ? `${whole(learned.scans)} from ${whole(learned.patients)} people` : "None"}</td>
                      <td className="pr-6">{test && whole(test.current.scans)}</td>
                      <td>{source.license}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Part>

        <Part title="What it can’t do">
          <ul className="grid gap-x-16 gap-y-8 md:grid-cols-2">
            {[
              ["Name other diseases", "It knows wet AMD, diabetic swelling, drusen and normal. Anything else may come back as “not sure”, or under the wrong name."],
              ["See beyond the slice", "One scan covers a few millimeters around the center. Trouble elsewhere in the eye, such as glaucoma, stays invisible."],
              ["Read photos or color scans", "It learned from gray scans only. It turns away color pictures."],
              ["Replace an eye exam", "It has never been tested in a clinic, and no regulator has approved it."],
            ].map(([title, text]) => (
              <li key={title}>
                <h3 className="text-xl font-bold">{title}</h3>
                <p className="mt-2 max-w-[52ch]">{text}</p>
              </li>
            ))}
          </ul>
          <p className="mt-10 text-lg">
            <Link href="/benchmarks" className="link">
              Every test result, with the scans it missed
            </Link>
          </p>
        </Part>

        <Part title="Use it in your own code">
          <p className="max-w-[64ch] text-lg">
            The site uses the same public API. Send a scan of up to 4 MB, and get back the four scores, a “not sure” flag and a heat
            map. Scans are read in memory and not stored.
          </p>
          <pre className="mt-6 overflow-x-auto bg-limbus p-6 text-base leading-relaxed text-white">
            <code>{`curl -F "file=@scan.png" ${API_BASE_URL}/v1/analyze

{
  "predicted_class": "DRUSEN",
  "confidence": ${steps().confidence},
  "probabilities": { ${steps().list} },
  "ood": { "is_ood": false, "reasons": [] },
  …
}`}</code>
          </pre>
          <p className="mt-6 flex flex-wrap gap-x-8 gap-y-3 text-lg">
            <a href={`${API_BASE_URL}/docs`} className="link">
              API reference
            </a>
            <a href={REPOSITORY} className="link">
              Source code
            </a>
          </p>
        </Part>
      </div>
    </>
  );
}

/** The real reply for the scan above, so the example can't drift from what the API says. */
function steps() {
  const { probabilities } = scans.steps;
  return {
    confidence: Math.max(...Object.values(probabilities)).toFixed(3),
    list: Object.entries(probabilities)
      .map(([code, share]) => `"${code}": ${share.toFixed(3)}`)
      .join(", "),
  };
}

function Part({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="border-t-2 border-limbus py-16 first:border-t-0 lg:py-20">
      <h2 className="text-4xl leading-[1.05] font-bold tracking-tight">{title}</h2>
      <div className="mt-6">{children}</div>
    </section>
  );
}
