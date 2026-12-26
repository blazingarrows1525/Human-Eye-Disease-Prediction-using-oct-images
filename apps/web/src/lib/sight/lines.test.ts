import assert from "node:assert/strict";
import { test } from "node:test";
import { judgeLines, SPOKES } from "./lines.ts";
import { dice } from "./simulate.ts";

test("believes in astigmatism when the same direction stands out however the fan is turned", () => {
  assert.deepEqual(judgeLines([92, 88, 85]), { astigmatism: true, axis: 90 });
  assert.deepEqual(judgeLines([175, 5, 178]), { astigmatism: true, axis: 0 }, "0 and 180 degrees are the same line");
  assert.deepEqual(judgeLines([null, null, null]), { astigmatism: false, axis: null });
  assert.equal(judgeLines([45, null, null]).astigmatism, false);
});

test("isn’t fooled often by people who just pick any line", () => {
  const roll = dice(31);
  const step = 180 / SPOKES;
  const random = () => step * Math.floor(SPOKES * roll());
  const fooled = Array.from({ length: 2000 }, () => judgeLines([random(), random(), random()])).filter((found) => found.astigmatism).length;
  assert.ok(fooled < 160, `${fooled} of 2000`);
});
