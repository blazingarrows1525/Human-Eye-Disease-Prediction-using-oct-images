import assert from "node:assert/strict";
import { test } from "node:test";
import { canPin, closeUp, COLUMN, isWide, LENGTH, openView, poseAt, project, REACH, RETINA, SCAN, SHARPEST, type Layout } from "./camera.ts";

/** Measured on the page: small phone, phone, tablet, laptop, big screen. */
const SCREENS: Layout[] = [
  { width: 360, height: 640, eye: { x: 180, y: 320, radius: 100 }, menu: 92, button: 564, density: 3 },
  { width: 390, height: 844, eye: { x: 195, y: 400, radius: 150 }, menu: 92, button: 768, density: 3 },
  { width: 820, height: 1180, eye: { x: 410, y: 640, radius: 300 }, menu: 68, button: 1104, density: 2 },
  { width: 1440, height: 810, eye: { x: 720, y: 430, radius: 240 }, menu: 68, button: 734, density: 1 },
  { width: 2560, height: 1300, eye: { x: 1280, y: 720, radius: 430 }, menu: 68, button: 1224, density: 1 },
];
const moments = Array.from({ length: 371 }, (_, i) => (i * LENGTH) / 370);

test("the scene ends exactly as it starts", () => {
  for (const screen of SCREENS) assert.deepEqual(poseAt(LENGTH, screen), poseAt(0, screen));
  assert.deepEqual(poseAt(0, SCREENS[3]), {
    x: 720, y: 430, scale: 1, tilt: 0, iris: 0, scan: 0, float: 0, name: 1, words: 1, line: 0, caption: 0,
    labels: { retina: 0, iris: 0, scan: 0 }, past: 0,
  });
});

test("nothing jumps", () => {
  for (const screen of SCREENS) {
    for (let i = 1; i < moments.length; i++) {
      const [a, b] = [poseAt(moments[i - 1], screen), poseAt(moments[i], screen)];
      assert.ok(Math.hypot(b.x - a.x, b.y - a.y) < 0.02 * screen.height, `moves too far at ${moments[i]}`);
      assert.ok(Math.abs(b.scale - a.scale) < 0.05 && Math.abs(b.tilt - a.tilt) < 3 && Math.abs(b.iris - a.iris) < 0.1);
    }
  }
});

test("up close the eye is whole, sharp, and clear of the menu and the button", () => {
  for (const screen of SCREENS) {
    const { x, y, scale } = closeUp(screen);
    const radius = scale * screen.eye.radius;
    assert.ok(scale > 1, "the camera comes closer");
    assert.ok(x - radius >= -0.5 && x + radius <= screen.width + 0.5);
    assert.ok(y - radius >= screen.menu && y + radius <= screen.button);
    assert.ok(2 * radius * screen.density <= SHARPEST);
    if (!isWide(screen)) assert.ok(screen.button - (y + radius) >= 60, "room for a line under it");
    else assert.ok(x - radius >= 300, "room for a line beside it");
  }
});

test("the parts and their names fit on every screen", () => {
  for (const screen of SCREENS) {
    const { x, y, scale } = openView(screen);
    const radius = scale * screen.eye.radius;
    assert.ok(y + radius * REACH.top >= screen.menu && y + radius * REACH.bottom <= screen.button);
    // The longest name takes up to 100 pixels, line and all.
    assert.ok(x - 1.03 * radius >= 16 && x + COLUMN * radius + 100 <= screen.width - 12);
    assert.ok(radius >= 80);
  }
});

test("no part passes through another, or covers one once they are open", () => {
  for (const t of moments) {
    const { iris, scan, float } = poseAt(t, SCREENS[3]);
    if (scan > 0) assert.ok(iris > float + scan * SCAN.height + 0.05, `the scan reaches the iris at ${t}`);
    if (float > 0) assert.ok(scan > 0.35, `the scan floats before it is out at ${t}`);
  }
  const { iris, float, tilt } = poseAt(2.75, SCREENS[3]);
  const lowest = project(0, 1, iris, tilt)[1];
  const [scanTop, scanBottom] = [project(0, 0, float + SCAN.height, tilt)[1], project(0, 0, float, tilt)[1]];
  assert.ok(lowest < scanTop, "the iris stays above the scan");
  assert.ok(scanBottom < project(0, -RETINA, 0, tilt)[1], "the scan stays above the retina");
});

test("a window too low for the scene and the button doesn't get pinned", () => {
  assert.ok(SCREENS.every(canPin));
  assert.ok(!canPin({ width: 844, height: 390, eye: { x: 422, y: 210, radius: 80 }, menu: 56, button: 330, density: 3 }));
});
