import assert from "node:assert/strict";
import { test } from "node:test";
import { dice } from "./simulate.ts";
import { levelOfPrint, printSize, SENTENCES, sentencesFor, summarize, wordsPerMinute } from "./reading.ts";

test("every sentence is about as long, and its check word is really in it", () => {
  for (const { text, word, others } of SENTENCES) {
    const words = text.split(" ").length;
    assert.ok(words >= 10 && words <= 13, `${words} words: ${text}`);
    assert.ok(text.length >= 52 && text.length <= 68, `${text.length} characters: ${text}`);
    const plain = text.toLowerCase();
    assert.ok(new RegExp(`\\b${word}\\b`).test(plain), text);
    assert.ok(others.length === 2 && others.every((other) => !plain.includes(other)), text);
  }
  assert.equal(new Set(SENTENCES.map(({ text }) => text)).size, SENTENCES.length);
});

test("knows how large print looks from reading distance", () => {
  // Newspaper print has lower-case letters about 1.45 mm tall, which is 20/50 to an eye 40 centimeters away.
  assert.ok(Math.abs(levelOfPrint(1.45, 400) - 0.4) < 0.02);
  assert.equal(printSize(0.4).name, "newspaper text");
  assert.equal(printSize(0.3).name, "small print on medicine leaflets");
});

test("counts standard words, so short words don’t make fast readers", () => {
  assert.equal(Math.round(wordsPerMinute("a".repeat(60), 3000)), 200);
});

test("finds the smallest print read and where reading slows down", () => {
  const found = summarize([
    { level: 0.9, speed: 180, read: true },
    { level: 0.8, speed: 200, read: true },
    { level: 0.7, speed: 210, read: true },
    { level: 0.6, speed: 190, read: true },
    { level: 0.5, speed: 120, read: true },
    { level: 0.4, speed: 0, read: false },
  ]);
  assert.deepEqual(found, { smallest: 0.5, speed: 200, comfortable: 0.6 });
  assert.equal(summarize([{ level: 0.9, speed: 0, read: false }]), null);
});

test("doesn't believe speeds that nobody reaches out loud", () => {
  const line = (level: number, speed: number) => ({ level, speed, read: true });
  assert.deepEqual(summarize([line(0.9, 190), line(0.8, 1900), line(0.7, 210), line(0.6, 200)]), { smallest: 0.6, speed: 200, comfortable: 0.6 });
  assert.deepEqual(summarize([line(0.9, 1900), line(0.8, 1500)]), { smallest: 0.8, speed: null, comfortable: null });
});

test("each eye reads its own sentences, so the second can't remember them", () => {
  const roll = dice(51);
  const [right, left] = [sentencesFor("right", roll), sentencesFor("left", roll)];
  assert.ok(right.length >= 12 && left.length >= 12);
  assert.equal(new Set([...right, ...left].map(({ text }) => text)).size, right.length + left.length);
});
