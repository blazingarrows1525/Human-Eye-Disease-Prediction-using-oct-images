import assert from "node:assert/strict";
import { test } from "node:test";
import { chanceAt, PAPER, startFocus, type Eyesight, type Look } from "./focus.ts";
import { FAR, SHARPNESS } from "./plan.ts";
import { dice } from "./simulate.ts";
import { startSearch } from "./threshold.ts";

const DESK = 550;
const ROOM = 3000;

/** The sharpness test, taken by somebody from this far away. */
function rings(person: Eyesight, distance: number, plan: typeof SHARPNESS, floor: number, roll: () => number): Look[] {
  const search = startSearch({ ...plan, floor });
  const looks: Look[] = [];
  while (!search.done()) {
    const level = search.next();
    const right = roll() < chanceAt({ distance, level, choices: plan.choices }, person);
    search.answer(level, right);
    looks.push({ distance, level, choices: plan.choices, right });
  }
  return looks;
}

/** The glasses test: rings at the distances it asks for. */
function guided(person: Eyesight, distances: number[], looks: Look[], roll: () => number) {
  const focus = startFocus(looks);
  while (!focus.done()) {
    const ask = focus.next(distances, () => -0.1);
    focus.answer({ ...ask, choices: 8, right: roll() < chanceAt({ ...ask, choices: 8 }, person) });
  }
  return focus.result();
}

const somebodyWith = (glasses: number, roll: () => number, focusing = 5): Eyesight => ({
  glasses,
  focusing,
  best: -0.15 + 0.2 * roll(),
  blur: 1.9 + 1.5 * roll(),
});

test("tells from near and far rings alone who needs glasses for distance", () => {
  const roll = dice(21);
  const run = (glasses: number) => {
    const person = somebodyWith(glasses, roll);
    return startFocus([...rings(person, DESK, SHARPNESS, 0, roll), ...rings(person, ROOM, FAR, -0.4, roll)]).result();
  };
  const fine = Array.from({ length: 40 }, () => run(0));
  const short = Array.from({ length: 40 }, () => run(-1.25));
  assert.ok(fine.filter((found) => found.distance === "fine").length >= 36, `${fine.filter((found) => found.distance === "fine").length} of 40 fine`);
  assert.ok(short.filter((found) => found.distance === "short-sighted").length >= 37, `${short.filter((found) => found.distance === "short-sighted").length} of 40 short-sighted`);
});

test("finds the power of glasses to within about two thirds of a diopter on average", () => {
  const roll = dice(22);
  const errors = Array.from({ length: 60 }, () => {
    const glasses = -1.5 - 5.5 * roll();
    const person = somebodyWith(glasses, roll);
    return guided(person, [100, 120, 145, 175, 210, 250, 300, 360, 430, 520, 620], [], roll).glasses - glasses;
  });
  const typical = errors.reduce((sum, e) => sum + Math.abs(e), 0) / errors.length;
  const lean = errors.reduce((sum, e) => sum + e, 0) / errors.length;
  assert.ok(typical < 0.45, `typical error ${typical.toFixed(2)}`);
  assert.ok(Math.abs(lean) < 0.25, `leans ${lean.toFixed(2)}`);
});

test("gets close with nothing but a sheet of paper as a ruler", () => {
  const roll = dice(23);
  const errors = Array.from({ length: 40 }, () => {
    const glasses = -1 - 4 * roll();
    const person = somebodyWith(glasses, roll);
    const before = [...rings(person, DESK, SHARPNESS, 0, roll), ...rings(person, ROOM, FAR, -0.4, roll)];
    return Math.abs(guided(person, PAPER.a4, before, roll).glasses - glasses);
  });
  const typical = errors.reduce((sum, e) => sum + e, 0) / errors.length;
  assert.ok(typical < 0.6, `typical error ${typical.toFixed(2)}`);
});

test("its stated range holds the truth about as often as it claims", () => {
  const roll = dice(24);
  const held = Array.from({ length: 60 }, () => {
    const glasses = -1 - 5 * roll();
    const found = guided(somebodyWith(glasses, roll), [100, 145, 210, 300, 430, 620], [], roll);
    return found.low <= glasses && glasses <= found.high;
  }).filter(Boolean).length;
  assert.ok(held >= 45, `${held} of 60`);
});

test("spots eyes that see far but can no longer focus near", () => {
  const roll = dice(25);
  const run = (focusing: number) => {
    const person = somebodyWith(0, roll, focusing);
    return startFocus([...rings(person, 400, SHARPNESS, 0, roll), ...rings(person, ROOM, FAR, -0.4, roll)]).result();
  };
  assert.ok(Array.from({ length: 40 }, () => run(0.5)).filter((found) => found.reading).length >= 34);
  assert.ok(Array.from({ length: 40 }, () => run(7)).filter((found) => found.reading).length <= 3);
});

test("doesn’t blame glasses when no distance is sharp", () => {
  const roll = dice(26);
  const cloudy: Eyesight = { glasses: 0, focusing: 5, best: 0.5, blur: 2.6 };
  const runs = Array.from({ length: 40 }, () => startFocus([...rings(cloudy, DESK, SHARPNESS, 0, roll), ...rings(cloudy, ROOM, FAR, -0.4, roll)]).result());
  assert.ok(runs.filter((found) => found.distance !== "short-sighted").length >= 36);
});
