import assert from "node:assert/strict";
import { test } from "node:test";
import { CONFUSION, fromLight, NEUTRAL, reach, shade, toLight, type Axis } from "./light.ts";

const close = (a: number, b: number, within: number) => assert.ok(Math.abs(a - b) < within, `${a} is not ${b}`);
const AXES = Object.keys(CONFUSION) as Axis[];

/** How strongly a color drives the long, medium and short cones (Smith and Pokorny, from Judd-Vos XYZ). */
function cones([r, g, b]: number[]) {
  const x = 0.4124 * r + 0.3576 * g + 0.1805 * b;
  const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const z = 0.0193 * r + 0.1192 * g + 0.9505 * b;
  return { long: 0.15514 * x + 0.54312 * y - 0.03286 * z, medium: -0.15514 * x + 0.45684 * y + 0.03286 * z, short: 0.00801 * z };
}

test("screen codes and light convert both ways", () => {
  for (const code of [0, 9, 64, 128, 224, 255]) close(fromLight(toLight(code)), code, 1e-6);
  close(toLight(128), 0.2159, 0.0005);
});

test("a colored dot is exactly as bright as asked, and drawable", () => {
  for (const axis of AXES) {
    for (const brightness of [0.09, 0.12, 0.16]) {
      const rgb = shade(axis, reach(axis), brightness);
      close(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2], brightness, 1e-4);
      assert.ok(rgb.every((channel) => channel >= 0 && channel <= 1), `${axis} ${rgb}`);
    }
  }
});

test("each set of colors looks the same to the eye it is meant to catch", () => {
  // Without red cones, only the medium and short cones are left to tell two colors apart.
  const seenBy = { protan: ["medium", "short"], deutan: ["long", "short"], tritan: ["long", "medium"] } as const;
  for (const axis of AXES) {
    const [a, b] = seenBy[axis];
    const gray = cones(shade(axis, 0, 0.12));
    const tinted = cones(shade(axis, reach(axis), 0.12));
    const change = tinted[a] / tinted[b] / (gray[a] / gray[b]) - 1;
    assert.ok(Math.abs(change) < 0.03, `${axis} sees a ${(100 * change).toFixed(1)}% change`);
  }
});

test("the screen can go well past the normal limit on every axis", () => {
  for (const axis of AXES) assert.ok(reach(axis) > 2.5 * CONFUSION[axis].limit, `${axis} reaches ${reach(axis)}`);
  close(NEUTRAL.u, 0.1977, 1e-9);
});
