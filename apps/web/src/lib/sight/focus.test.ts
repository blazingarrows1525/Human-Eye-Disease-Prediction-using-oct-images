import assert from "node:assert/strict";
import { test } from "node:test";
import { chanceAt, chanceOfRed, fromPaper, MOST_PLUS, startFocus, STRONGEST, type Answer, type Eyesight, type Look } from "./focus.ts";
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
  const errors = Array.from({ length: 30 }, () => {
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
    return Math.abs(guided(person, fromPaper("a4"), before, roll).glasses - glasses);
  });
  const typical = errors.reduce((sum, e) => sum + e, 0) / errors.length;
  assert.ok(typical < 0.6, `typical error ${typical.toFixed(2)}`);
});

test("its stated range holds the truth about as often as it claims", () => {
  const roll = dice(24);
  const held = Array.from({ length: 30 }, () => {
    const glasses = -1 - 5 * roll();
    const found = guided(somebodyWith(glasses, roll), [100, 145, 210, 300, 430, 620], [], roll);
    return found.low <= glasses && glasses <= found.high;
  }).filter(Boolean).length;
  assert.ok(held >= 24, `${held} of 30`);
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

/** Rings through reading glasses of a known power, at the distances a sheet of paper gives. */
function throughLens(person: Eyesight, lens: number, roll: () => number, rounds = 16) {
  const focus = startFocus([], { rounds });
  while (!focus.done()) {
    const ask = { ...focus.next(fromPaper("a4"), () => 0, lens), lens, choices: 8 };
    focus.answer({ ...ask, right: roll() < chanceAt(ask, person) });
  }
  return focus.result();
}
const average = (numbers: number[]) => numbers.reduce((sum, n) => sum + n, 0) / numbers.length;

test("a bare eye that needs plus power looks fine from afar, and says so", () => {
  const roll = dice(41);
  const found = Array.from({ length: 30 }, () => startFocus(rings(somebodyWith(1.5, roll), ROOM, FAR, -0.4, roll)).result());
  assert.ok(found.every(({ distance }) => distance !== "short-sighted"));
  // It can't know how much plus, so it mustn't claim to.
  assert.ok(found.filter(({ high }) => high === MOST_PLUS).length >= 27);
});

test("says so when a power is too strong to see its end", () => {
  const eye: Eyesight = { glasses: -8, focusing: 5, best: 0, blur: 2.6 };
  const roll = dice(46);
  const found = startFocus(Array.from({ length: 30 }, (_, i) => ({ distance: ROOM, level: 0.2 + 0.04 * i, choices: 8 })).map((look) => ({ ...look, right: roll() < chanceAt(look, eye) }))).result();
  assert.equal(found.low, STRONGEST);
  assert.equal(found.distance, "short-sighted");
});

test("reading glasses bring plus and minus powers into reach", () => {
  const roll = dice(42);
  const errors = Array.from({ length: 25 }, () => {
    const glasses = -2 + 3.5 * roll();
    return throughLens(somebodyWith(glasses, roll), 2.5, roll).glasses - glasses;
  });
  assert.ok(average(errors.map(Math.abs)) < 0.45, `typical error ${average(errors.map(Math.abs)).toFixed(2)}`);
  assert.ok(Math.abs(average(errors)) < 0.25, `leans ${average(errors).toFixed(2)}`);
  const far = Array.from({ length: 15 }, () => throughLens(somebodyWith(1.5, roll), 2.5, roll));
  assert.ok(far.filter(({ distance }) => distance === "long-sighted").length >= 11, `${far.filter(({ distance }) => distance === "long-sighted").length} of 15 long-sighted`);
  const none = Array.from({ length: 15 }, () => throughLens(somebodyWith(0, roll), 2.5, roll));
  assert.ok(none.filter(({ distance }) => distance === "long-sighted").length <= 2);
});

test("red looks sharper beyond the far point and green before it", () => {
  const eye: Eyesight = { glasses: -2, focusing: 1, best: 0, blur: 2.6 };
  assert.ok(chanceOfRed({ distance: 900 }, eye) > 0.9);
  assert.ok(chanceOfRed({ distance: 300 }, eye) < 0.1);
  assert.ok(chanceOfRed({ distance: 900, lens: 2 }, { ...eye, glasses: 0 }) > 0.9);
});

test("red and green alone find the power, without knowing how sharp the eye is", () => {
  const roll = dice(43);
  const errors = Array.from({ length: 50 }, () => {
    const lens = roll() < 0.5 ? 0 : 2.5;
    const glasses = lens - 1.5 - 3 * roll();
    const person = somebodyWith(glasses, roll);
    const focus = startFocus([], { rounds: 12 });
    while (!focus.done()) {
      const ask = { distance: focus.nextTint(fromPaper("a4"), lens), lens };
      focus.answer({ ...ask, red: roll() < chanceOfRed(ask, person) });
    }
    return Math.abs(focus.result().glasses - glasses);
  });
  assert.ok(average(errors) < 0.5, `typical error ${average(errors).toFixed(2)}`);
});

test("near rings tell the power of reading glasses", () => {
  const roll = dice(44);
  const errors = Array.from({ length: 25 }, () => {
    const focusing = 0.5 + 4 * roll();
    const person = somebodyWith(-1.5 * roll(), roll, focusing);
    const before = rings(person, ROOM, FAR, -0.4, roll);
    const focus = startFocus(before, { rounds: 16, wanted: "add" });
    while (!focus.done()) {
      const ask = { ...focus.next(fromPaper("a4"), () => 0), choices: 8 };
      focus.answer({ ...ask, right: roll() < chanceAt(ask, person) });
    }
    return Math.abs(focus.result().add.value - Math.max(0, 2.5 - focusing / 2));
  });
  assert.ok(average(errors) < 0.4, `typical error ${average(errors).toFixed(2)}`);
});

test("a pinhole takes most of the blur away", () => {
  const eye: Eyesight = { glasses: -4, focusing: 5, best: 0, blur: 2.6 };
  const look = { distance: DESK, level: 0.35, choices: 8 };
  assert.ok(chanceAt({ ...look, pinhole: true }, eye) > chanceAt(look, eye) + 0.3);
});

test("all answers together beat each test alone", () => {
  const roll = dice(45);
  const alone: number[] = [];
  const together: number[] = [];
  for (let i = 0; i < 15; i++) {
    const glasses = -3 + 4 * roll();
    const person = somebodyWith(glasses, roll);
    const looks: Answer[] = [...rings(person, DESK, SHARPNESS, 0, roll), ...rings(person, ROOM, FAR, -0.4, roll)];
    const first = startFocus(looks).result();
    const focus = startFocus(looks, { rounds: 16 });
    while (!focus.done()) {
      const ask = { ...focus.next(fromPaper("a4"), () => 0, 2.5), lens: 2.5, choices: 8 };
      focus.answer({ ...ask, right: roll() < chanceAt(ask, person) });
    }
    alone.push(Math.abs(first.glasses - glasses));
    together.push(Math.abs(focus.result().glasses - glasses));
  }
  assert.ok(average(together) < 0.35 && average(together) < average(alone), `${average(together).toFixed(2)} against ${average(alone).toFixed(2)}`);
});

test("notices an eye that stays unsharp even in focus, and no healthy one", () => {
  const roll = dice(47);
  const run = (best: number) => {
    const eye: Eyesight = { glasses: -4, focusing: 5, best, blur: 2.6 };
    return guided(eye, fromPaper("a4"), rings(eye, DESK, SHARPNESS, 0, roll), roll).dull;
  };
  assert.ok(Array.from({ length: 12 }, () => run(0.65)).filter(Boolean).length >= 9);
  assert.equal(Array.from({ length: 12 }, () => run(0)).filter(Boolean).length, 0);
});
