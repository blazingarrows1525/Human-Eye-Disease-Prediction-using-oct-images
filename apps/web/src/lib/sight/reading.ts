import { gapMm } from "./screen.ts";

/** Print sizes from headlines down, in logMAR. A letter without a stem is five gaps tall, like the rings. */
export const PRINT = { largest: 1, step: 0.1, smallest: -0.1 };

/** How tall a letter like x has to be, in millimeters. */
export const letterHeight = (level: number, distance: number) => 5 * gapMm(level, distance);
export const levelOfPrint = (height: number, distance: number) => Math.log10(height / letterHeight(0, distance));

const SIZES = [
  { level: 0.9, name: "headlines" },
  { level: 0.7, name: "large-print books" },
  { level: 0.5, name: "ordinary books" },
  { level: 0.4, name: "newspaper text" },
  { level: 0.3, name: "small print on medicine leaflets" },
  { level: 0.1, name: "the smallest footnotes" },
];

/** What somebody can read who manages this size at 40 centimeters. */
export const printSize = (level: number) => SIZES.findLast((size) => size.level >= level - 0.05) ?? SIZES[0];

export interface Sentence {
  text: string;
  /** A word that is in the sentence, and two that aren't. */
  word: string;
  others: [string, string];
}

/** All about as long, with everyday words, so that only the size of the print makes them harder. */
export const SENTENCES: Sentence[] = [
  { text: "The old boat came back to the harbor just before it got dark.", word: "harbor", others: ["island", "bridge"] },
  { text: "My sister put three warm loaves of bread on the kitchen table.", word: "bread", others: ["soup", "cheese"] },
  { text: "We walked along the river until the rain began to fall again.", word: "rain", others: ["snow", "fog"] },
  { text: "The teacher read the letter twice and then gave it to Daniel.", word: "letter", others: ["poem", "menu"] },
  { text: "Nobody could find the small key that opens the garden gate.", word: "garden", others: ["cellar", "school"] },
  { text: "A gray cat slept on the window sill while the music played.", word: "window", others: ["sofa", "carpet"] },
  { text: "They painted the front door blue because green had sold out.", word: "blue", others: ["yellow", "white"] },
  { text: "The train to the coast leaves at nine from the last platform.", word: "nine", others: ["seven", "four"] },
  { text: "His grandfather still repairs clocks in a shop by the church.", word: "clocks", others: ["shoes", "bikes"] },
  { text: "Please bring two lemons and a bag of sugar from the market.", word: "lemons", others: ["apples", "onions"] },
  { text: "The children counted forty birds on the wire above the road.", word: "birds", others: ["trucks", "stars"] },
  { text: "Her new bicycle has a bell that sounds like a little duck.", word: "bell", others: ["horn", "lamp"] },
  { text: "It took the farmer all morning to move the horses uphill.", word: "horses", others: ["sheep", "goats"] },
  { text: "I left my umbrella on the bus and had to run home wet.", word: "umbrella", others: ["wallet", "jacket"] },
  { text: "The bus was so full that we stood until we reached the lake.", word: "lake", others: ["airport", "forest"] },
  { text: "She keeps a silver ring and two old coins in a wooden box.", word: "ring", others: ["watch", "spoon"] },
  { text: "Two brown dogs ran across the field to meet the old farmer.", word: "dogs", others: ["foxes", "ponies"] },
  { text: "The baker opens his shop at five and closes it before noon.", word: "five", others: ["eight", "ten"] },
  { text: "After dinner my uncle plays the piano and everybody sings.", word: "piano", others: ["guitar", "drums"] },
  { text: "A strong wind blew the red kite over the roof of the barn.", word: "kite", others: ["balloon", "flag"] },
  { text: "The doctor wrote his number on the back of a yellow card.", word: "yellow", others: ["green", "purple"] },
  { text: "My brother planted three apple trees behind the new house.", word: "apple", others: ["cherry", "plum"] },
  { text: "The museum is free on Sunday but closed every second Monday.", word: "museum", others: ["library", "theater"] },
  { text: "They waited an hour for the ferry and shared a warm blanket.", word: "blanket", others: ["sandwich", "pillow"] },
  { text: "The clerk put the heavy suitcase on the scale and frowned.", word: "suitcase", others: ["package", "basket"] },
  { text: "On cold mornings the windows of the car are covered in ice.", word: "ice", others: ["mud", "dust"] },
];

const shuffled = <T,>(list: T[], roll: () => number) => list.map((item) => ({ item, at: roll() })).sort((a, b) => a.at - b.at).map(({ item }) => item);

/** Each eye gets half of the sentences, so that the second eye can't answer from memory. */
export const sentencesFor = (eye: "right" | "left", roll: () => number) =>
  shuffled(SENTENCES.filter((_, i) => i % 2 === (eye === "right" ? 0 : 1)), roll).map((sentence) => ({ ...sentence, choices: shuffled([sentence.word, ...sentence.others], roll) }));

/** Six characters count as one word, the usual measure, so short words don't make fast readers. */
export const wordsPerMinute = (characters: string, milliseconds: number) => (characters.length / 6) * (60000 / milliseconds);

export interface Line {
  level: number;
  speed: number;
  read: boolean;
}

export interface ReadingAnswer {
  smallest: number;
  /** In words per minute, at sizes that are easy to read, or null when they were too fast to have read out loud. */
  speed: number | null;
  /** The smallest print they still read at nearly full speed. */
  comfortable: number | null;
}

/** Fast talkers reach about 300 words a minute. Whoever is faster than this skimmed, or pressed the button early. */
const FASTEST = 400;

export function summarize(lines: Line[]): ReadingAnswer | null {
  const read = lines.filter((line) => line.read);
  if (!read.length) return null;
  const least = (some: Line[]) => Math.min(...some.map(({ level }) => level));
  const spoken = read.filter((line) => line.speed <= FASTEST);
  if (!spoken.length) return { smallest: least(read), speed: null, comfortable: null };
  const fastest = spoken.map(({ speed }) => speed).sort((a, b) => b - a).slice(0, 3);
  const speed = fastest.reduce((sum, n) => sum + n, 0) / fastest.length;
  return { smallest: least(read), speed: Math.round(speed), comfortable: least(spoken.filter((line) => line.speed >= 0.8 * speed)) };
}
