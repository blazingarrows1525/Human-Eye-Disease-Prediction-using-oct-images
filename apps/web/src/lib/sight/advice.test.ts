import assert from "node:assert/strict";
import { test } from "node:test";
import { advise } from "./advice.ts";
import type { Threshold } from "./threshold.ts";

const found = (value: number, spread = 0.1): Threshold => ({ value, low: value - spread, high: value + spread, beyondScreen: false, beyondRange: false });
const fine = { straight: true, marks: [] };

test("bent or missing lines are urgent, whatever else is fine", () => {
  const advice = advise({ sharpRight: found(0), sharpLeft: found(0), gridRight: fine, gridLeft: { straight: false, marks: [] } });
  assert.equal(advice.urgency, "now");
  assert.deepEqual(advice.reasons, ["bent-lines"]);
});

test("asks for an exam when sight is weak, uneven or faint", () => {
  assert.deepEqual(advise({ sharpRight: found(0.45), sharpLeft: found(0.42) }), { urgency: "soon", reasons: ["not-sharp"] });
  assert.deepEqual(advise({ sharpRight: found(0.25), sharpLeft: found(-0.1) }), { urgency: "soon", reasons: ["uneven"] });
  assert.deepEqual(advise({ contrast: found(-1.2) }), { urgency: "soon", reasons: ["faint"] });
});

test("doesn't alarm people over small differences or weak color vision", () => {
  assert.deepEqual(advise({ sharpRight: found(0.1), sharpLeft: found(0), contrast: found(-1.9), gridRight: fine }), { urgency: "routine", reasons: [] });
  assert.equal(advise({ color: { protan: "weak", deutan: "normal", tritan: "normal" } }).urgency, "routine");
});
