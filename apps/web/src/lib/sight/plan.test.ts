import assert from "node:assert/strict";
import { test } from "node:test";
import { AXES, BENT, colorSearch, judgeBent, judgeColor } from "./plan.ts";
import { dice, examine, somebody } from "./simulate.ts";
import { startSearch } from "./threshold.ts";

const roll = dice(5);

function judge(threshold: number, axis: (typeof AXES)[number]) {
  const plan = colorSearch(axis);
  return judgeColor(axis, examine(startSearch(plan), somebody(threshold, roll), plan.choices, roll));
}

test("rarely calls normal color vision weak", () => {
  // Median thresholds of adults up to 60 are 0.004 to 0.0065 (Paramei and Oakley, 2014, table 2).
  const answers = AXES.flatMap((axis) => Array.from({ length: 100 }, () => judge(Math.log10(0.0035 + 0.003 * roll()), axis)));
  const weak = answers.filter((answer) => answer === "weak").length;
  assert.ok(weak <= 6, `${weak} of ${answers.length}`);
});

test("catches eyes that lack one kind of cone", () => {
  for (const axis of AXES) {
    const answers = Array.from({ length: 60 }, () => judge(5, axis));
    assert.ok(answers.filter((answer) => answer === "weak").length >= 57, axis);
  }
});

test("calls a circle bent only when an eye clearly needs more than healthy ones", () => {
  const run = (threshold: number) => judgeBent(examine(startSearch({ ...BENT, floor: BENT.min }), somebody(threshold, roll), BENT.choices, roll));
  // Healthy adults need -0.80, give or take 0.12 (Ku and others, 2016). Older ones need about -0.70.
  const healthy = Array.from({ length: 150 }, () => run(-0.75 + 0.24 * (roll() - 0.5)));
  assert.ok(healthy.filter((answer) => answer === "weak").length <= 3);
  const swollen = Array.from({ length: 60 }, () => run(0));
  assert.ok(swollen.filter((answer) => answer === "weak").length >= 55);
});
