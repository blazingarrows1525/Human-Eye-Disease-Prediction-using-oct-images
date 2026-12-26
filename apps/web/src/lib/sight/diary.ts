import type { Results } from "./advice.ts";

/** Results somebody chose to keep, in their own browser and nowhere else. */
export interface Entry {
  /** Like 2026-12-26. */
  day: string;
  results: Results;
}

const NAME = "eye-diary";
const MOST = 60;

const isEntry = (thing: unknown): thing is Entry => {
  const { day, results } = (thing ?? {}) as Partial<Entry>;
  return typeof day === "string" && typeof results === "object" && results !== null && "right" in results && "left" in results;
};

export function readDiary(storage: Storage): Entry[] {
  try {
    const entries: unknown = JSON.parse(storage.getItem(NAME) ?? "[]");
    return Array.isArray(entries) ? entries.filter(isEntry) : [];
  } catch {
    return [];
  }
}

/** Says whether it worked: browsers refuse in private windows or when they're full. */
export function keep(storage: Storage, entry: Entry): boolean {
  const others = readDiary(storage).filter(({ day }) => day !== entry.day);
  const entries = [...others, entry].sort((a, b) => a.day.localeCompare(b.day)).slice(-MOST);
  try {
    storage.setItem(NAME, JSON.stringify(entries));
    return true;
  } catch {
    return false;
  }
}

export const forget = (storage: Storage) => storage.removeItem(NAME);

/** How one number changed over time, on the days it was measured. */
export const history = (entries: Entry[], pick: (results: Results) => number | undefined) =>
  entries.flatMap(({ day, results }) => {
    const value = pick(results);
    return value === undefined ? [] : [{ day, value }];
  });
