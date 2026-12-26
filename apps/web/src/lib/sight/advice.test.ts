import assert from "node:assert/strict";
import { test } from "node:test";
import { advise, merge, type EyeResults, type Results } from "./advice.ts";
import type { Focus } from "./focus.ts";
import type { Threshold } from "./threshold.ts";

const found = (value: number, spread = 0.1): Threshold => ({ value, low: value - spread, high: value + spread, beyondScreen: false, beyondRange: false });
const fine = { straight: true, marks: [] };
const both = (right: EyeResults, left: EyeResults = right, rest: Partial<Results> = {}): Results => ({ right, left, ...rest });
const focus = (distance: Focus["distance"], reading = false): Focus => ({ glasses: -1.5, low: -2, high: -1, distance, reading });
const side = (x: number) => [3, 9, 15].flatMap((y) => [6, 12, 18].map((at) => [x * at, y] as const));

test("bent or missing lines are urgent, whatever else is fine", () => {
  const advice = advise(both({ near: found(0), grid: fine }, { near: found(0), grid: { straight: false, marks: [] } }));
  assert.deepEqual(advice, { urgency: "now", reasons: ["bent-lines"] });
});

test("the same side missing in both eyes is an emergency, gaps in one eye need an exam", () => {
  const half = { missed: side(1), trust: "good" as const };
  assert.deepEqual(advise(both({ field: half })), { urgency: "now", reasons: ["half-missing"] });
  assert.deepEqual(advise(both({ field: half }, { field: { missed: [], trust: "good" } })), { urgency: "soon", reasons: ["gaps"] });
  assert.equal(advise(both({ field: { missed: side(1), trust: "clicks" } })).urgency, "routine", "an answer nobody can believe");
  assert.equal(advise(both({ field: { missed: side(1).slice(0, 4), trust: "good" } })).urgency, "routine");
});

test("blur that glasses explain asks for glasses, other blur for an exam", () => {
  const blurry = { near: found(0), far: found(0.6) };
  assert.deepEqual(advise(both({ ...blurry, focus: focus("short-sighted") })), { urgency: "glasses", reasons: ["short-sighted"] });
  assert.deepEqual(advise(both({ near: found(0.5), pinhole: found(0.1) })), { urgency: "glasses", reasons: ["pinhole-helps"] });
  assert.deepEqual(advise(both({ near: found(0.5), pinhole: found(0.45) })), { urgency: "soon", reasons: ["not-sharp"] });
  assert.deepEqual(advise(both({ near: found(0.45) })), { urgency: "soon", reasons: ["not-sharp"] });
  assert.deepEqual(advise(both({ near: found(0.2), focus: focus("fine", true) })), { urgency: "glasses", reasons: ["reading-glasses"] });
});

test("asks for an exam when sight is uneven or faint, or circles look bent", () => {
  assert.deepEqual(advise(both({ near: found(0.25) }, { near: found(-0.1) })), { urgency: "soon", reasons: ["uneven"] });
  assert.deepEqual(advise(both({}, {}, { contrast: found(-1.2) })), { urgency: "soon", reasons: ["faint"] });
  assert.deepEqual(advise(both({ bent: found(0.1, 0.2) }, { bent: found(-0.8) })), { urgency: "soon", reasons: ["bent-circle"] });
});

test("doesn't alarm people over small differences, dry eyes or weak color vision", () => {
  assert.deepEqual(advise(both({ near: found(0.1), grid: fine, bent: found(-0.7) }, { near: found(0) }, { contrast: found(-1.9) })), { urgency: "routine", reasons: [] });
  assert.equal(advise(both({}, {}, { color: { protan: "weak", deutan: "weak", tritan: "unclear" } })).urgency, "routine");
  assert.equal(advise(both({}, {}, { dry: { seconds: 5, complaints: 4 } })).urgency, "routine");
});

test("takes weak blue vision seriously, because people are hardly ever born with it", () => {
  assert.deepEqual(advise(both({}, {}, { color: { protan: "normal", deutan: "normal", tritan: "weak" } })), { urgency: "soon", reasons: ["weak-blue"] });
});

test("adds new findings to old ones, eye by eye", () => {
  const all = merge(both({ near: found(0) }, {}), { right: { far: found(1) }, contrast: found(-2) });
  assert.equal(all.right.near?.value, 0);
  assert.equal(all.right.far?.value, 1);
  assert.equal(all.contrast?.value, -2);
  assert.deepEqual(all.left, {});
});
