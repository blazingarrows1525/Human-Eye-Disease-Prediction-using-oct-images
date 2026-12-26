import assert from "node:assert/strict";
import { test } from "node:test";
import { eyeSpan, startGauge } from "./gauge.ts";
import { dice } from "./simulate.ts";

/** Both irises of a face this far from a camera, turned to the side by some degrees. Everything else is left out. */
function face(distance: number, turned = 0, jitter = 0, roll = dice(1)) {
  const [width, height, focal, apart] = [1280, 720, 1000, 63];
  const half = (focal * apart) / distance / 2;
  const angle = (turned * Math.PI) / 180;
  const shake = () => jitter * (roll() - 0.5);
  const iris = (side: number) => ({ x: 0.5 + (side * half * Math.cos(angle) + shake()) / width, y: 0.4 + shake() / height, z: (side * half * Math.sin(angle)) / width });
  const landmarks = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 }));
  landmarks[468] = iris(-1);
  landmarks[473] = iris(1);
  return eyeSpan(landmarks, width, height);
}

test("follows somebody who leans in, to within a few percent", () => {
  const roll = dice(41);
  const gauge = startGauge(550);
  let now = 0;
  for (; now < 4000; now += 200) gauge.see(face(550, 0, 2, roll), now);
  assert.ok(Math.abs(gauge.distance(now)! - 550) < 20, `${gauge.distance(now)}`);
  for (; now < 6000; now += 200) gauge.see(face(400, 0, 2, roll), now);
  assert.ok(Math.abs(gauge.distance(now)! - 400) < 20, `${gauge.distance(now)}`);
});

test("a turned head isn’t mistaken for a distant one", () => {
  const gauge = startGauge(500);
  let now = 0;
  for (; now < 4000; now += 200) gauge.see(face(500), now);
  for (; now < 6000; now += 200) gauge.see(face(500, 25), now);
  assert.ok(Math.abs(gauge.distance(now)! - 500) < 10);
});

test("says nothing before it has settled, or once it loses the face", () => {
  const gauge = startGauge(500);
  gauge.see(face(500), 0);
  assert.equal(gauge.distance(10), null);
  let now = 0;
  for (; now < 4000; now += 200) gauge.see(face(500), now);
  assert.ok(gauge.distance(now));
  for (; now < 6500; now += 200) gauge.see(null, now);
  assert.equal(gauge.distance(now), null);
});
