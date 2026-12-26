import assert from "node:assert/strict";
import { test } from "node:test";
import { SHARPNESS } from "./plan.ts";
import { dice, examine, somebody } from "./simulate.ts";
import { startSearch } from "./threshold.ts";

/** Runs whole tests on made-up people whose true eyesight is known. */
function examineMany(count: number, floor = -0.4, truth = (roll: () => number) => -0.2 + 1.1 * roll()) {
  const roll = dice(7);
  return Array.from({ length: count }, () => {
    const real = truth(roll);
    return { real, ...examine(startSearch({ ...SHARPNESS, floor }), somebody(real, roll), SHARPNESS.choices, roll) };
  });
}

test("lands within 0.17 logMAR of the truth in 95 of 100 simulated tests, with no lean either way", () => {
  const errors = examineMany(400).map((run) => run.value - run.real);
  const bias = errors.reduce((sum, e) => sum + e, 0) / errors.length;
  const worst = errors.map(Math.abs).sort((a, b) => a - b)[Math.floor(0.95 * errors.length)];
  assert.ok(Math.abs(bias) < 0.02, `bias ${bias.toFixed(3)}`);
  assert.ok(worst < 0.17, `95% within ${worst.toFixed(3)}`);
});

test("its stated range holds the truth about as often as it claims", () => {
  const runs = examineMany(400);
  const held = runs.filter((run) => run.low <= run.real && run.real <= run.high).length / runs.length;
  assert.ok(held > 0.91, `held ${held}`);
});

test("never shows a ring the screen can't draw", () => {
  const search = startSearch({ ...SHARPNESS, floor: 0.2 });
  while (!search.done()) {
    const level = search.next();
    assert.ok(level >= 0.2 - 1e-9);
    search.answer(level, true);
  }
});

test("says so when eyesight is finer than the screen", () => {
  assert.ok(examineMany(60, 0.2, () => -0.1).filter((run) => run.beyondScreen).length >= 57);
  assert.equal(examineMany(60, 0.2, () => 0.6).filter((run) => run.beyondScreen).length, 0);
  // One chart line short of the finest ring, claiming "or better" must be rare.
  assert.ok(examineMany(200, 0.2, () => 0.3).filter((run) => run.beyondScreen).length <= 8);
});

test("says so when somebody only guesses", () => {
  const flagged = examineMany(40, -0.4, () => 9).filter((run) => run.beyondRange).length;
  assert.ok(flagged >= 36, `flagged ${flagged} of 40`);
});
