import assert from "node:assert/strict";
import { test } from "node:test";
import { pointing, startPointer, startTether, type Body } from "./pose.ts";

/** Somebody facing the camera, shoulders 0.2 of the picture apart. Their right hand is on the picture's left. */
const REST: Body = {
  torso: 0.3,
  nose: { x: 0.5, y: 0.2 },
  left: { shoulder: { x: 0.6, y: 0.35 }, elbow: { x: 0.62, y: 0.52 }, wrist: { x: 0.62, y: 0.68 } },
  right: { shoulder: { x: 0.4, y: 0.35 }, elbow: { x: 0.38, y: 0.52 }, wrist: { x: 0.38, y: 0.68 } },
};
const move = (side: "left" | "right", elbow: [number, number], wrist: [number, number], body = REST): Body => ({
  ...body,
  [side]: { ...body[side], elbow: { x: elbow[0], y: elbow[1] }, wrist: { x: wrist[0], y: wrist[1] } },
});
/** The same person, but this much larger in the picture. */
const zoom = (body: Body, by: number): Body => ({ ...body, torso: body.torso && body.torso * by });
const covering = move("left", [0.63, 0.48], [0.54, 0.24]);

test("hanging arms and a hand over an eye are no answer", () => {
  assert.equal(pointing(REST), null);
  assert.equal(pointing(covering), null);
});

test("reads the direction as the person means it, not as the camera sees it", () => {
  assert.equal(pointing(move("right", [0.3, 0.36], [0.16, 0.36], covering)), 0, "their right");
  assert.equal(pointing(move("right", [0.33, 0.28], [0.23, 0.18], covering)), 1, "up and right");
  assert.equal(pointing(move("right", [0.38, 0.3], [0.38, 0.12], covering)), 2, "up");
  assert.equal(pointing(move("right", [0.42, 0.42], [0.58, 0.42], covering)), 4, "across to their left");
  const other = move("right", [0.37, 0.48], [0.46, 0.24]);
  assert.equal(pointing(move("left", [0.7, 0.36], [0.84, 0.36], other)), 4, "their left");
  assert.equal(pointing(move("left", [0.67, 0.28], [0.77, 0.18], other)), 3, "up and left");
});

test("doesn’t count an arm that points down or at the camera", () => {
  assert.equal(pointing(move("right", [0.32, 0.45], [0.22, 0.56], covering)), null);
  assert.equal(pointing(move("right", [0.39, 0.4], [0.385, 0.41], covering)), null);
});

/** What a camera sees that looks fifteen times a second, or every so many milliseconds. */
function watch(pointer: ReturnType<typeof startPointer>, body: Body | null, from: number, to: number, every = 66) {
  const answers: number[] = [];
  for (let now = from; now < to; now += every) {
    const { answer } = pointer.see(body, now);
    if (answer !== null) answers.push(answer);
  }
  return answers;
}
const right = move("right", [0.3, 0.36], [0.16, 0.36], covering);
const up = move("right", [0.38, 0.3], [0.38, 0.12], covering);

test("an answer has to be held, and counts once until the arm comes down", () => {
  const pointer = startPointer();
  assert.deepEqual(watch(pointer, right, 0, 400), [], "passing through");
  assert.deepEqual(watch(pointer, up, 400, 1200), []);
  assert.deepEqual(watch(pointer, up, 1200, 3000), [2]);
  assert.equal(pointer.see(up, 3000).towards, null, "an answer that was taken is over");
  assert.deepEqual(watch(pointer, covering, 3000, 3600), []);
  assert.deepEqual(watch(pointer, up, 3600, 4800), [2], "the same answer again");
});

test("one dropped frame doesn’t lose the answer", () => {
  const pointer = startPointer();
  assert.deepEqual(watch(pointer, right, 0, 400), []);
  pointer.see(null, 400);
  assert.deepEqual(watch(pointer, right, 466, 1100), [0]);
});

test("works on computers that manage only two or three pictures a second", () => {
  const pointer = startPointer();
  assert.deepEqual(watch(pointer, right, 0, 2400, 400), [0]);
  assert.deepEqual(watch(pointer, covering, 2400, 3600, 400), []);
  assert.deepEqual(watch(pointer, right, 3600, 6000, 400), [0]);
});

test("notices somebody who walks toward the screen, but not a turn or a lost frame", () => {
  const tether = startTether();
  tether.hold();
  assert.equal(tether.closer(zoom(REST, 0.6), 0), false, "still getting into place");
  assert.equal(tether.closer(REST, 1000), false);
  assert.equal(tether.closer(zoom(REST, 1.05), 3000), false);
  assert.equal(tether.closer(zoom(REST, 1.4), 3100), false, "one frame proves nothing");
  assert.equal(tether.closer(zoom(REST, 1.4), 3900), false);
  assert.equal(tether.closer(zoom(REST, 1.4), 4300), true);
  assert.equal(tether.closer(zoom(REST, 1), 4400), false);
  assert.equal(tether.closer({ ...REST, torso: null }, 4500), false, "hips out of the picture");
});
