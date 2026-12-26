export type Eye = "right" | "left";
export type TestName =
  | "sharpness"
  | "far"
  | "glasses"
  | "lines"
  | "reading"
  | "pinhole"
  | "contrast"
  | "color"
  | "grid"
  | "field"
  | "bent"
  | "dry";

type OneEye = "sharpness" | "glasses" | "lines" | "pinhole" | "grid" | "field" | "bent";
export type Stage = { name: "signs" | "card" | "distance" | Exclude<TestName, OneEye> } | { name: OneEye; eye: Eye };

export interface Test {
  name: TestName;
  title: string;
  text: string;
  minutes: number;
}

/** What people want to know, and the tests that answer it. The order is the one they are taken in. */
export const QUESTIONS: { title: string; text: string; tests: Test[] }[] = [
  {
    title: "Do I need glasses?",
    text: "Wear for all of these what you usually wear. The result then says whether that is still right for you.",
    tests: [
      { name: "sharpness", title: "Sharpness", text: "Rings shrink until you can’t find the gap. The result reads like an eye chart’s, 20/20 or 6/6.", minutes: 3 },
      { name: "far", title: "Far sight", text: "The same from across the room, where short sight shows. Point with your arm and the camera reads your answer.", minutes: 4 },
      { name: "glasses", title: "Glasses power", text: "How close must a ring come before it’s sharp? That tells roughly what glasses you’d need, with a sheet of paper as the ruler.", minutes: 4 },
      { name: "lines", title: "Line check", text: "If one line in a fan keeps looking darker than the others, your eye may bend light unevenly, which is called astigmatism.", minutes: 1 },
      { name: "reading", title: "Reading", text: "Read sentences that get smaller. You learn your reading speed and the smallest print you manage.", minutes: 2 },
      { name: "pinhole", title: "Pinhole", text: "Look again through a tiny hole in a card. If you see better, glasses can fix the blur. If you don’t, have your eyes looked at.", minutes: 2 },
    ],
  },
  {
    title: "Are my eyes healthy?",
    text: "These look for what an eye chart misses. Some eye diseases leave your reading sharp for years.",
    tests: [
      { name: "contrast", title: "Contrast", text: "Rings fade into gray. Cataracts, glaucoma and diabetes can dull contrast while the eye chart still looks fine.", minutes: 1 },
      { name: "color", title: "Color", text: "A tinted ring hides among gray dots. Each of the three kinds of cone in your eye gets its own color to find.", minutes: 2 },
      { name: "grid", title: "Center of sight", text: "A grid of straight lines. If some bend or vanish, the macula may be swollen, which is what this site’s scans show.", minutes: 1 },
      { name: "field", title: "Side vision", text: "Dots flash around the point you look at. Glaucoma takes these places first, and nobody notices until a lot is gone.", minutes: 4 },
      { name: "bent", title: "Bent circle", text: "Four circles, one of them not quite round. A macula that starts to swell loses the knack for telling.", minutes: 3 },
      { name: "dry", title: "Dry eyes", text: "How long can you go without blinking? Dry eyes sting early, and they blur your sight on and off.", minutes: 1 },
    ],
  },
];

export const TESTS = QUESTIONS.flatMap(({ tests }) => tests);
/** The short check: the tests that find the most in the least time. */
export const SHORT: TestName[] = ["sharpness", "contrast", "color", "grid"];
export const minutes = (tests: TestName[]) => TESTS.filter(({ name }) => tests.includes(name)).reduce((sum, test) => sum + test.minutes, 0);

const ONE_EYE: TestName[] = ["sharpness", "glasses", "lines", "pinhole", "grid", "field", "bent"] satisfies OneEye[];

export function stagesOf(tests: TestName[]): Stage[] {
  // A look through a pinhole means nothing without one past it.
  const all = tests.includes("pinhole") && !tests.includes("sharpness") ? (["sharpness", ...tests] as TestName[]) : tests;
  return TESTS.filter(({ name }) => all.includes(name)).flatMap(({ name }) =>
    ONE_EYE.includes(name) ? (["right", "left"] as const).map((eye) => ({ name, eye }) as Stage) : [{ name } as Stage],
  );
}

export const other = (eye: Eye): Eye => (eye === "right" ? "left" : "right");
