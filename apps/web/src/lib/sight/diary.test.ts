import assert from "node:assert/strict";
import { test } from "node:test";
import { history, keep, readDiary, type Entry } from "./diary.ts";
import type { Threshold } from "./threshold.ts";

const found = (value: number): Threshold => ({ value, low: value - 0.1, high: value + 0.1, beyondScreen: false, beyondRange: false });
function shelf(): Storage {
  const items = new Map<string, string>();
  return {
    getItem: (key: string) => items.get(key) ?? null,
    setItem: (key: string, value: string) => void items.set(key, value),
    removeItem: (key: string) => void items.delete(key),
  } as unknown as Storage;
}
const entry = (day: number, value: number): Entry => ({ day: `2026-12-${String(day).padStart(2, "0")}`, results: { right: { near: found(value) }, left: {} } });

test("keeps results in order, and only the last of each day", () => {
  const box = shelf();
  keep(box, entry(5, 0.2));
  keep(box, entry(3, 0.1));
  keep(box, entry(5, 0));
  assert.deepEqual(readDiary(box).map(({ day }) => day), ["2026-12-03", "2026-12-05"]);
  assert.deepEqual(history(readDiary(box), ({ right }) => right.near?.value), [
    { day: "2026-12-03", value: 0.1 },
    { day: "2026-12-05", value: 0 },
  ]);
});

test("starts empty when the storage is missing, blocked or broken", () => {
  const box = shelf();
  assert.deepEqual(readDiary(box), []);
  box.setItem("eye-diary", "{not json");
  assert.deepEqual(readDiary(box), []);
  box.setItem("eye-diary", '[{"day":3}]');
  assert.deepEqual(readDiary(box), []);
  const blocked = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } } as unknown as Storage;
  assert.deepEqual(readDiary(blocked), []);
  assert.equal(keep(blocked, entry(1, 0)), false);
});
