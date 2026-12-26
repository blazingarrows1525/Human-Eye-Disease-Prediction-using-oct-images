import assert from "node:assert/strict";
import { test } from "node:test";
import { BARS, drawBars, drawCircle, drawRing, makePlate } from "./draw.ts";
import { toLight } from "./light.ts";
import { dice } from "./simulate.ts";

let seed = 9;
const roll = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const WHITE = { background: 1, ink: 0 };

/** Average light of the pixels for which `where` holds, given their distance from the middle. */
function light(pixels: Uint8ClampedArray, size: number, where: (x: number, y: number) => boolean) {
  let [sum, count] = [0, 0];
  for (let i = 0; i < size * size; i++) {
    const [x, y] = [(i % size) + 0.5 - size / 2, size / 2 - Math.floor(i / size) - 0.5];
    if (!where(x, y)) continue;
    sum += toLight(pixels[4 * i]);
    count++;
  }
  return sum / count;
}

test("the gap opens in the direction asked for, counted from the right and turning left", () => {
  const gap = 10;
  for (let direction = 0; direction < 8; direction++) {
    const { pixels, size } = drawRing({ gap, direction, ...WHITE, roll });
    const at = (turn: number) => {
      const angle = ((direction + turn) * Math.PI) / 4;
      return light(pixels, size, (x, y) => Math.hypot(x - 20 * Math.cos(angle), y - 20 * Math.sin(angle)) < 3);
    };
    assert.equal(at(0), 1, `open at ${direction}`);
    for (let turn = 1; turn < 8; turn++) assert.equal(at(turn), 0, `closed at ${direction} + ${turn}`);
  }
});

test("a ring only a few pixels wide still holds the right amount of ink", () => {
  // Ring area less the gap, in units of one gap squared: 4 pi minus the slot.
  for (const gap of [1, 1.3, 2.6]) {
    let ink = 0;
    for (let i = 0; i < 40; i++) {
      const { pixels, size } = drawRing({ gap, direction: i % 8, ...WHITE, roll });
      ink += (1 - light(pixels, size, () => true)) * size * size;
    }
    const expected = (4 * Math.PI - 1.02) * gap * gap;
    assert.ok(Math.abs(ink / 40 / expected - 1) < 0.03, `gap ${gap}: ${(ink / 40 / expected).toFixed(3)}`);
  }
});

test("shows contrasts far finer than one step of the screen", () => {
  const background = toLight(188);
  for (const contrast of [0.004, 0.01, 0.05]) {
    const { pixels, size } = drawRing({ gap: 60, direction: 0, background, ink: background * (1 - contrast), roll });
    const ring = light(pixels, size, (x, y) => x < 0 && Math.abs(Math.hypot(x, y) - 120) < 25);
    const outside = light(pixels, size, (x, y) => Math.hypot(x, y) < 80);
    assert.ok(Math.abs(outside - background) < 1e-9, "the background is even");
    assert.ok(Math.abs(1 - ring / outside - contrast) < 0.0006, `${contrast}: ${(1 - ring / outside).toFixed(4)}`);
  }
});

test("only the ring of a color plate is tinted, and no dots overlap", () => {
  const dots = makePlate({ axis: "protan", step: 0.05, direction: 2, roll });
  assert.ok(dots.length > 500, `${dots.length} dots`);
  const tinted = dots.filter((dot) => dot.inRing);
  assert.ok(tinted.length > 100);
  assert.equal(tinted.filter((dot) => dot.y > 0 && Math.abs(dot.x) < 0.07).length, 0, "the gap is at the top");
  const redness = (dot: (typeof dots)[number]) => toLight(dot.rgb[0]) / (toLight(dot.rgb[0]) + toLight(dot.rgb[1]) + toLight(dot.rgb[2]));
  const mean = (list: typeof dots) => list.reduce((sum, dot) => sum + redness(dot), 0) / list.length;
  assert.ok(Math.abs(mean(tinted) - mean(dots.filter((dot) => !dot.inRing))) > 0.05);
  dots.forEach((a, i) =>
    dots.slice(0, i).forEach((b) => assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= a.radius + b.radius, "dots overlap")),
  );
});

/** Where the middle of the contour lies in one direction, from the light along that direction. */
function contourAt(pixels: Uint8ClampedArray, size: number, angle: number, radius: number) {
  let [sum, weights] = [0, 0];
  for (let r = radius - 6; r <= radius + 6; r += 0.25) {
    const [x, y] = [size / 2 + r * Math.cos(angle), size / 2 - r * Math.sin(angle)];
    const extra = Math.max(0, toLight(pixels[4 * (Math.floor(y) * size + Math.floor(x))]) - 0.27);
    sum += extra * r;
    weights += extra;
  }
  return sum / weights;
}

test("bends a circle by a fraction of a pixel, eight times around", () => {
  const roll = dice(8);
  const draw = (bend: number) => drawCircle({ radius: 60, bend, thickness: 5, turn: 0, roll });
  const around = (picture: { pixels: Uint8ClampedArray; size: number }, first: number) => {
    const angles = Array.from({ length: 8 }, (_, i) => first + (i * Math.PI) / 4);
    return angles.reduce((sum, angle) => sum + contourAt(picture.pixels, picture.size, angle, 60), 0) / 8;
  };
  const bent = draw(0.8);
  const swing = around(bent, 0) - around(bent, Math.PI / 8);
  assert.ok(Math.abs(swing - 1.6) < 0.35, `swings by ${swing.toFixed(2)} pixels`);
  const round = draw(0);
  assert.ok(Math.abs(around(round, 0) - around(round, Math.PI / 8)) < 0.3);
});

test("a bent circle is no brighter than a round one", () => {
  const light = (bend: number) => {
    const { pixels } = drawCircle({ radius: 60, bend, thickness: 5, turn: 1, roll: dice(9) });
    let sum = 0;
    for (let i = 0; i < pixels.length; i += 4) sum += toLight(pixels[i]);
    return sum / (pixels.length / 4);
  };
  assert.ok(Math.abs(light(3) / light(0) - 1) < 0.004, `${light(3)} against ${light(0)}`);
});

test("lines have exactly the light of the gray around them, so blur makes them vanish", () => {
  for (const angle of [0, 30, 90, 135]) {
    const { pixels, size } = drawBars({ width: 2.3, angle, roll: dice(61) });
    let sum = 0;
    for (let i = 0; i < size * size; i++) sum += toLight(pixels[4 * i]);
    const mean = sum / (size * size);
    assert.ok(Math.abs(mean / toLight(BARS.gray) - 1) < 0.01, `${angle} degrees: ${mean}`);
  }
});

test("lines run the way they are asked to", () => {
  const { pixels, size } = drawBars({ width: 3, angle: 0, roll: () => 0.5 });
  const at = (x: number, y: number) => pixels[4 * ((size / 2 - y) * size + size / 2 + x)];
  assert.ok(at(0, 0) > 240 && at(8, 0) > 240, "bright in the middle, all along");
  assert.ok(at(0, 4) < 40 && at(0, -5) < 40, "dark on both sides");
  assert.equal(at(0, 12), BARS.gray, "gray outside");
});
