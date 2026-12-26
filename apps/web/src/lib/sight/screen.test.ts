import assert from "node:assert/strict";
import { test } from "node:test";
import { blindSpotDistance, distanceToTest, finestLogMar, gapMm, snellen } from "./screen.ts";

const close = (a: number, b: number, within: number) => assert.ok(Math.abs(a - b) < within, `${a} is not ${b}`);

test("the 6/6 ring has a 1.75 mm gap at 6 meters, as printed charts do", () => {
  close(gapMm(0, 6000), 1.745, 0.001);
  close(5 * gapMm(1, 6000), 87.27, 0.05);
});

test("the blind spot starts 13.5 degrees out", () => {
  close(blindSpotDistance(127.2), 530, 1);
});

test("knows the finest ring a screen can draw", () => {
  // A 0.18 mm laptop pixel is one arcminute wide at 62 cm.
  close(finestLogMar(619, 1 / 0.18), 0, 0.005);
  close(distanceToTest(0, 1 / 0.18), 619, 1);
});

test("turns logMAR into chart notation", () => {
  assert.deepEqual(snellen(0), { meters: "6/6", feet: "20/20" });
  assert.deepEqual(snellen(0.3), { meters: "6/12", feet: "20/40" });
  assert.deepEqual(snellen(-0.1), { meters: "6/4.8", feet: "20/16" });
  assert.deepEqual(snellen(1), { meters: "6/60", feet: "20/200" });
  // Printed charts round their lines, and nobody has a 20/22 line.
  assert.deepEqual(snellen(0.82), { meters: "6/38", feet: "20/125" });
  assert.deepEqual(snellen(0.04), { meters: "6/6", feet: "20/20" });
  assert.deepEqual(snellen(3), { meters: "6/150", feet: "20/500" });
});
