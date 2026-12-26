import assert from "node:assert/strict";
import { test } from "node:test";
import { advise, isEmpty, merge, type EyeResults, type Results, withoutFocus } from "./advice.ts";
import type { Focus } from "./focus.ts";
import type { Threshold } from "./threshold.ts";

const found = (value: number, spread = 0.1): Threshold => ({ value, low: value - spread, high: value + spread, beyondScreen: false, beyondRange: false });
const fine = { straight: true, marks: [] };
const both = (right: EyeResults, left: EyeResults = right, rest: Partial<Results> = {}): Results => ({ right, left, ...rest });
const focus = (distance: Focus["distance"], reading = false, glasses = -1.5): Focus => ({
  glasses,
  low: glasses - 0.5,
  high: glasses + 0.5,
  distance,
  focusing: reading ? 1 : 5,
  reading,
  dull: false,
  add: { value: reading ? 2 : 0, low: 0, high: 2.25 },
});
const cylinder = (value: number) => ({ astigmatism: true, direction: 0, cylinder: { value, low: value - 0.5, high: value + 0.5 } });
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
  const power = { glasses: -1, low: -1.5, high: -0.5 };
  const twice = merge(merge(all, { left: { powers: { glasses: power } } }), { left: { powers: { lens: power } } });
  assert.deepEqual(Object.keys(twice.left.powers ?? {}), ["glasses", "lens"]);
});

test("plus power, astigmatism and tired focus explain blur too", () => {
  assert.deepEqual(advise(both({ near: found(0.5), focus: focus("long-sighted", false, 1.5) })), { urgency: "glasses", reasons: ["long-sighted"] });
  assert.deepEqual(advise(both({ far: found(0.4), focus: focus("fine", false, -0.25), lines: cylinder(-1.5) })), { urgency: "glasses", reasons: ["astigmatism"] });
  assert.deepEqual(advise(both({ near: found(0.5), focus: focus("fine", true, 0) })), { urgency: "glasses", reasons: ["reading-glasses"] });
  assert.deepEqual(advise(both({ near: found(0.5), far: found(0.5), focus: focus("fine", true, 0) })).urgency, "soon", "weak focus up close doesn't blur the far side of a room");
});

test("little astigmatism is normal", () => {
  assert.deepEqual(advise(both({ near: found(0), lines: cylinder(-0.5) })), { urgency: "routine", reasons: [] });
});

test("very strong short sight needs a look at the retina, unless it's only what glasses leave over", () => {
  const strong = both({ near: found(0.9), focus: focus("short-sighted", false, -7) });
  assert.deepEqual(advise(strong), { urgency: "soon", reasons: ["very-short-sighted"] });
});

test("knowing what somebody wears is no result", () => {
  assert.equal(isEmpty({ right: {}, left: {}, worn: true }), true);
  assert.equal(isEmpty({ right: { near: found(0) }, left: {}, worn: true }), false);
});

test("glasses don't excuse an eye that stays unsharp even in focus", () => {
  const dull = { ...focus("short-sighted"), dull: true };
  assert.deepEqual(advise(both({ near: found(0.7), focus: dull })), { urgency: "soon", reasons: ["not-sharp", "short-sighted"] });
});

test("with other glasses on, only what looks at the retina still counts", () => {
  const power = { glasses: -1, low: -1.5, high: -0.5 };
  const grid = { bent: true, missing: false } as never;
  const all = both({ powers: { glasses: power }, grid }, {}, { worn: true });
  const after = withoutFocus(all);
  assert.deepEqual(after.right, { grid });
  assert.equal("worn" in after, false);
});
