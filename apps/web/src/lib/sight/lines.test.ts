import assert from "node:assert/strict";
import { test } from "node:test";
import { fromPaper, type Eyesight, type Focus } from "./focus.ts";
import { axisOf, chanceOfLines, judgeLines, prescription, SPOKES, startCylinder } from "./lines.ts";
import { dice } from "./simulate.ts";

test("believes in astigmatism when the same direction stands out however the fan is turned", () => {
  assert.deepEqual(judgeLines([92, 88, 85]), { astigmatism: true, direction: 90 });
  assert.deepEqual(judgeLines([175, 5, 178]), { astigmatism: true, direction: 0 }, "0 and 180 degrees are the same line");
  assert.deepEqual(judgeLines([null, null, null]), { astigmatism: false, direction: null });
  assert.equal(judgeLines([45, null, null]).astigmatism, false);
});

test("isn’t fooled often by people who just pick any line", () => {
  const roll = dice(31);
  const step = 180 / SPOKES;
  const random = () => step * Math.floor(SPOKES * roll());
  const fooled = Array.from({ length: 2000 }, () => judgeLines([random(), random(), random()])).filter((found) => found.astigmatism).length;
  assert.ok(fooled < 160, `${fooled} of 2000`);
});

test("names the axis the way opticians do", () => {
  // Their rule of thirty: the clock hour the sharpest line points to, times thirty.
  assert.equal(axisOf(60), 30, "one o’clock");
  assert.equal(axisOf(30), 60, "two o’clock");
  assert.equal(axisOf(0), 90, "three o’clock");
  assert.equal(axisOf(150), 120, "four o’clock");
  assert.equal(axisOf(90), 180, "six o’clock");
});

test("measures how strong the astigmatism is", () => {
  const roll = dice(32);
  const errors = Array.from({ length: 16 }, () => {
    const [sphere, cylinder] = [-0.5 + roll(), -0.5 - 2 * roll()];
    const middle = sphere + cylinder / 2;
    const known: Focus = { glasses: middle + 0.6 * (roll() - 0.5), low: middle - 0.5, high: middle + 0.5, distance: "unclear", focusing: 4, reading: false, dull: false, add: { value: 0, low: 0, high: 0 } };
    const eye = { best: -0.3 + 0.2 * roll(), blur: 1.1 + 0.8 * roll(), focusing: 4 };
    const search = startCylinder(known, 2.5);
    while (!search.done()) {
      const ask = search.next(fromPaper("a4"), () => 0);
      const person: Eyesight = { ...eye, glasses: sphere + (ask.crossed ? cylinder : 0) };
      search.answer({ ...ask, right: roll() < chanceOfLines({ ...ask, lens: 2.5 }, person) });
    }
    return search.result().cylinder.value - cylinder;
  });
  const typical = errors.reduce((sum, e) => sum + Math.abs(e), 0) / errors.length;
  assert.ok(typical < 0.45, `typical error ${typical.toFixed(2)}`);
});

test("writes a power the way opticians do", () => {
  assert.deepEqual(prescription(-1.6, -0.72), { sphere: -1.25, cylinder: -0.75 });
  assert.deepEqual(prescription(0.1, null), { sphere: 0, cylinder: null });
});
