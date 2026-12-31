import assert from "node:assert/strict";
import { test } from "node:test";
import { GAPS, NAMES, opened, PARTS, row, VIEWS } from "./anatomy.ts";
import { axisOf, canPin, closeUp, IRIS, isWide, LENGTH, nameAt, openView, poseAt, SHARPEST, wholeEye, type Layout } from "./camera.ts";
import { spreadOut } from "./turn.ts";

/** Measured on the page: small phone, phone, tablet, small laptop, laptop, big screen. */
const SCREENS: Layout[] = [
  { width: 360, height: 640, eye: { x: 180, y: 335, radius: 104 }, menu: 92, button: 564, density: 3 },
  { width: 390, height: 844, eye: { x: 195, y: 383, radius: 140 }, menu: 92, button: 768, density: 3 },
  { width: 820, height: 1180, eye: { x: 410, y: 640, radius: 289 }, menu: 68, button: 1104, density: 2 },
  { width: 1280, height: 600, eye: { x: 640, y: 350, radius: 171 }, menu: 68, button: 532, density: 1 },
  { width: 1440, height: 810, eye: { x: 720, y: 455, radius: 261 }, menu: 68, button: 734, density: 1 },
  { width: 2560, height: 1300, eye: { x: 1280, y: 760, radius: 459 }, menu: 68, button: 1224, density: 1 },
];
const moments = Array.from({ length: 481 }, (_, i) => (i * LENGTH) / 480);

test("the scene ends exactly as it starts", () => {
  for (const screen of SCREENS) {
    const [start, end] = [poseAt(0, screen), poseAt(LENGTH, screen)];
    for (const key of Object.keys(start) as (keyof typeof start)[]) assert.ok(Math.abs(start[key] - end[key]) < 1e-6, key);
    assert.ok(Math.abs(start.size * IRIS - screen.eye.radius) < 1e-6);
    assert.deepEqual([start.iris, start.globe, start.turn, start.apart, start.parts, start.name], [1, 0, 0, 0, 0, 1]);
  }
});

test("nothing jumps", () => {
  for (const screen of SCREENS) {
    for (let i = 1; i < moments.length; i++) {
      const [a, b] = [poseAt(moments[i - 1], screen), poseAt(moments[i], screen)];
      assert.ok(Math.hypot(b.x - a.x, b.y - a.y) < 0.05 * Math.max(screen.width, screen.height), `moves too far at ${moments[i]}`);
      assert.ok(Math.abs(Math.log(b.size / a.size)) < 0.06, `grows too fast at ${moments[i]}`);
    }
  }
});

test("up close the iris is whole, sharp, and clear of the menu and the button", () => {
  for (const screen of SCREENS) {
    const { x, y, size } = closeUp(screen);
    const radius = size * IRIS;
    assert.ok(radius > screen.eye.radius, "the camera comes closer");
    assert.ok(x - radius >= -0.5 && x + radius <= screen.width + 0.5);
    assert.ok(y - radius >= screen.menu && y + radius <= screen.button);
    assert.ok(2 * radius * screen.density <= SHARPEST + 1);
    if (!isWide(screen)) assert.ok(screen.button - (y + radius) >= 60, "room for a line under it");
    else assert.ok(x - radius >= 300, "room for a line beside it");
  }
});

test("the whole eye fits before it opens", () => {
  for (const screen of SCREENS) {
    const { x, y, size } = wholeEye(screen);
    const { turn } = VIEWS[axisOf(screen)];
    const [left, top, width, height] = turn[turn.length - 1];
    assert.ok(x + left * size >= 0 && x + (left + width) * size <= screen.width);
    assert.ok(y + top * size >= screen.menu && y + (top + height) * size <= screen.button);
  }
});

test("the eye never turns or opens unless it is there, and is shut whenever pictures change", () => {
  for (const t of moments) {
    const { iris, globe, turn, apart, parts } = poseAt(t, SCREENS[4]);
    if (iris < 1) assert.equal(globe, 1, `a hole behind the fading iris at ${t}`);
    if (turn > 0.05) assert.equal(iris, 0, `the flat iris on a turned eye at ${t}`);
    if (parts > 0) assert.equal(turn, 1, `parts of an eye that still turns at ${t}`);
    if (apart > 0) assert.equal(parts, 1, `an open eye without its parts at ${t}`);
  }
});

test("parts keep their order, so none passes through another", () => {
  const inside = PARTS.filter((part) => part !== "near" && part !== "stopper");
  for (let i = 1; i < inside.length; i++) assert.ok(GAPS[inside[i]] - GAPS[inside[i - 1]] >= 7, `${inside[i - 1]} and ${inside[i]}`);
  assert.equal(GAPS.near, GAPS.sclera);
});

test("the camera passes every part while its name is there", () => {
  for (const screen of SCREENS) {
    const axis = axisOf(screen);
    for (const [i, { name, part }] of NAMES.entries()) {
      const seen = moments.some((t) => {
        const { x, y, size, apart } = poseAt(t, screen);
        const [left, top, width, height] = opened(axis, part).map((n) => n * size);
        return nameAt(t, i) === 1 && apart === 1 && x + left >= 0 && x + left + width <= screen.width && y + top >= screen.menu && y + top + height <= screen.button;
      });
      assert.ok(seen, `${name} at ${screen.width} x ${screen.height}`);
    }
  }
});

test("the opened eye stays sharp", () => {
  for (const screen of SCREENS) assert.ok(openView(screen).size * screen.density <= 41, `${screen.width} x ${screen.height}`);
  for (const axis of ["wide", "tall"] as const) assert.ok(row(axis).right > row(axis).left);
});

test("a window too low for the scene and the button doesn't get pinned", () => {
  assert.ok(SCREENS.every(canPin));
  assert.ok(!canPin({ width: 844, height: 390, eye: { x: 422, y: 210, radius: 80 }, menu: 56, button: 330, density: 3 }));
});

test("pictures of the turning eye load from the ends inward, each once", () => {
  assert.deepEqual(spreadOut(5), [0, 4, 2, 1, 3]);
  assert.deepEqual([...spreadOut(30)].sort((a, b) => a - b), Array.from({ length: 30 }, (_, i) => i));
});
