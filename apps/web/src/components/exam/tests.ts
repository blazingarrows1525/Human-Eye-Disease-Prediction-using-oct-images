export type Eye = "right" | "left";
export type TestName =
  | "sharpness"
  | "far"
  | "glasses"
  | "lens"
  | "tint"
  | "lines"
  | "close"
  | "reading"
  | "pinhole"
  | "contrast"
  | "color"
  | "grid"
  | "field"
  | "bent"
  | "dry";

type OneEye = "sharpness" | "glasses" | "lens" | "tint" | "lines" | "close" | "reading" | "pinhole" | "grid" | "field" | "bent";
export type Stage = { name: "signs" | "wear" | "card" | "distance" | Exclude<TestName, OneEye> } | { name: OneEye; eye: Eye };

export interface Test {
  name: TestName;
  title: string;
  text: string;
  minutes: number;
}

/** What people want to know, and the tests that answer it. The order is the one they are taken in. */
export const QUESTIONS: { title: string; text: string; tests: Test[] }[] = [
  {
    title: "What power do I need?",
    text: "Each of these gives a power in diopters, like −1.50, for your right eye and your left eye. The more of them you take, the surer the answer.",
    tests: [
      { name: "sharpness", title: "Sharpness", text: "Rings shrink until you can’t find the gap. The result reads like an eye chart’s, 20/20 or 6/6.", minutes: 3 },
      { name: "far", title: "Far sight", text: "The same from across the room, where short sight shows. Point with your arm and the camera reads your answer.", minutes: 4 },
      { name: "glasses", title: "Glasses power", text: "How close must a ring come before it’s sharp? That gives away your minus power, with a sheet of paper as the ruler.", minutes: 4 },
      { name: "lens", title: "Borrowed lens", text: "Look through anybody’s reading glasses. They bring plus powers into view, which hide from every other test.", minutes: 3 },
      { name: "tint", title: "Red and green", text: "Which side looks sharper? Your eye bends the two colors differently, and opticians use that to fine-tune glasses.", minutes: 3 },
      { name: "lines", title: "Astigmatism", text: "If lines in one direction look darker, your eye bends light unevenly. You learn the direction and how many diopters.", minutes: 4 },
      { name: "close", title: "Close focus", text: "How near can you still focus? That tells the power of the reading glasses you need, if you need any.", minutes: 3 },
      { name: "reading", title: "Reading", text: "Read sentences that get smaller. You learn your reading speed and the smallest print you manage.", minutes: 4 },
      { name: "pinhole", title: "Pinhole", text: "Look again through a tiny hole in a card. If you see better, glasses can fix the blur. If you don’t, have your eyes looked at.", minutes: 2 },
    ],
  },
  {
    title: "Are my eyes healthy?",
    text: "These look for what an eye chart misses, and what no glasses fix. That’s why they don’t give a power.",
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
/** The tests that together give the power of each eye. */
export const POWER: TestName[] = ["sharpness", "glasses", "lens", "lines"];
/** The tests in which being out of focus shows. */
export const showsPower = (name: string) => QUESTIONS[0].tests.some((test) => test.name === name);
/** The short check: the tests that find the most in the least time. */
export const SHORT: TestName[] = ["sharpness", "contrast", "color", "grid"];
export const minutes = (tests: TestName[]) => TESTS.filter(({ name }) => tests.includes(name)).reduce((sum, test) => sum + test.minutes, 0);

const ONE_EYE: TestName[] = ["sharpness", "glasses", "lens", "tint", "lines", "close", "reading", "pinhole", "grid", "field", "bent"] satisfies OneEye[];

export function stagesOf(tests: TestName[]): Stage[] {
  // A look through a pinhole means nothing without one past it.
  const all = tests.includes("pinhole") && !tests.includes("sharpness") ? (["sharpness", ...tests] as TestName[]) : tests;
  return TESTS.filter(({ name }) => all.includes(name)).flatMap(({ name }) =>
    ONE_EYE.includes(name) ? (["right", "left"] as const).map((eye) => ({ name, eye }) as Stage) : [{ name } as Stage],
  );
}

export const other = (eye: Eye): Eye => (eye === "right" ? "left" : "right");
