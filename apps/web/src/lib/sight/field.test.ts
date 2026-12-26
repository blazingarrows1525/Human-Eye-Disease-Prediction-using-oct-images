import assert from "node:assert/strict";
import { test } from "node:test";
import { MANY_MISSED, project, spotsFor, startField, type Spot } from "./field.ts";
import { dice } from "./simulate.ts";

const ROOM = { width: 290, height: 170, distance: 450 };

/** How much light, in decibels below the brightest, a healthy eye can miss at this spot (Chen and others, 2024). */
const healthy = ([x, y]: Spot) => 19 - 0.14 * Math.hypot(x, y);
const DOT = 12;

/** The normal distribution's running total. */
const below = (z: number) => 1 / (1 + Math.exp(-1.7 * z));

/** Somebody whose sight is `sees` decibels at each spot. Answers get less steady as sight fades (Henson and others, 2000). */
function examineField(eye: "right" | "left", sees: (spot: Spot) => number, roll: () => number, { peeks = false, jumpy = 0.02 } = {}) {
  const search = startField({ eye, ...ROOM, roll });
  let asked = 0;
  while (!search.done()) {
    assert.ok(++asked < 200, "it has to end");
    const flash = search.next();
    const { at, spot } = flash;
    if (at) assert.ok(Math.abs(at[0]) <= ROOM.width / 2 && Math.abs(at[1]) <= ROOM.height / 2, "every dot has to be on the screen");
    const level = spot && (flash.kind === "blind" ? (peeks ? 18 : -9) : sees(spot));
    const steady = level === null ? 1 : Math.min(9, Math.exp(3.27 - 0.081 * (level + 12)));
    const seen = level !== null && roll() < 0.97 * below((level - DOT) / steady);
    if (seen && at) search.answer([at[0] + 12 * (roll() - 0.5), at[1] + 12 * (roll() - 0.5)]);
    else search.answer(roll() < jumpy ? [200 * (roll() - 0.5), 100 * (roll() - 0.5)] : null);
  }
  return { ...search.result(), asked };
}

test("tests the 42 spots of the hospital pattern, mirrored for the left eye", () => {
  assert.equal(spotsFor("right").length, 42);
  assert.ok(!spotsFor("right").some(([x, y]) => x === 15 && Math.abs(y) === 3));
  assert.deepEqual(new Set(spotsFor("left").map(([x, y]) => `${-x},${y}`)), new Set(spotsFor("right").map(String)));
});

test("puts a dot where the angle says, wherever on the screen somebody is looking", () => {
  const [x, y] = project([0, 0], [45, 0], 400);
  assert.ok(Math.abs(x - 400) < 1e-6 && Math.abs(y) < 1e-6);
  const from: [number, number] = [-120, 40];
  const [toX, toY] = project(from, [21, -9], 400);
  const length = (v: number[]) => Math.hypot(...v);
  const [a, b] = [[...from, 400], [toX, toY, 400]];
  const angle = Math.acos(a.reduce((sum, n, i) => sum + n * b[i], 0) / length(a) / length(b)) * (180 / Math.PI);
  assert.ok(Math.abs(angle - (Math.atan(Math.hypot(Math.tan((21 * Math.PI) / 180), Math.tan((9 * Math.PI) / 180))) * 180) / Math.PI) < 0.01, `${angle}`);
});

test("leaves healthy eyes alone, and takes about a minute and a half per eye", () => {
  const roll = dice(11);
  const runs = Array.from({ length: 200 }, (_, i) => {
    const own = 2.4 * (roll() - 0.5);
    return examineField(i % 2 ? "right" : "left", (spot) => healthy(spot) + own, roll);
  });
  const alarms = runs.filter((run) => run.missed.length >= MANY_MISSED).length;
  assert.ok(alarms <= 2, `${alarms} false alarms in 200`);
  assert.ok(runs.filter((run) => run.trust !== "good").length <= 4);
  const asked = runs.reduce((sum, run) => sum + run.asked, 0) / runs.length;
  assert.ok(asked < 60, `${asked} dots`);
});

/** Glaucoma's typical damage: an arc above or below the center that starts at the blind spot and ends on the nose side. */
const arc = (depth: number) => ([x, y]: Spot) => {
  const far = Math.hypot(x, y);
  const hit = y > 0 && (far > 8 && far < 20) && x < 14;
  return healthy([x, y]) - (hit ? depth : 0);
};

test("finds the arcs that glaucoma leaves, unless they are still faint", () => {
  const roll = dice(12);
  const caught = (depth: number) =>
    Array.from({ length: 100 }, () => examineField("right", arc(depth), roll)).filter((run) => run.missed.length >= MANY_MISSED).length;
  const [deep, medium] = [caught(22), caught(13)];
  assert.ok(deep >= 97, `deep ${deep}`);
  assert.ok(medium >= 85, `medium ${medium}`);
});

test("finds the half that a stroke can take", () => {
  const run = examineField("left", ([x, y]) => (x > 0 ? -10 : healthy([x, y])), dice(3));
  assert.ok(run.missed.every(([x]) => x > 0) && run.missed.length > 17, `${run.missed.length}`);
});

test("notices clicks at nothing, and an eye that isn’t covered", () => {
  const roll = dice(4);
  const jumpy = Array.from({ length: 40 }, () => examineField("right", healthy, roll, { jumpy: 0.7 })).filter((run) => run.trust === "clicks").length;
  const peeking = Array.from({ length: 40 }, () => examineField("right", healthy, roll, { peeks: true })).filter((run) => run.trust === "uncovered").length;
  assert.ok(jumpy >= 34, `${jumpy}`);
  assert.ok(peeking >= 38, `${peeking}`);
});
