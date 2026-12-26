import assert from "node:assert/strict";
import { test } from "node:test";
import { AXES, colorSearch, judgeColor } from "./plan.ts";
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
