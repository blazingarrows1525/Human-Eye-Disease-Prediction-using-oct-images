import { drawCircle, makePlate } from "@/lib/sight/draw";
import { spotsFor } from "@/lib/sight/field";
import { dice } from "@/lib/sight/simulate";
import type { TestName } from "../tests";
import { TINTS } from "../TintTest";

/** What each test looks like, small enough to fit in a lens. */

const SIZE = 512;
const INK = "#10252c";
type Pen = CanvasRenderingContext2D;

function ring(pen: Pen, x: number, y: number, gap: number, turn: number, color = "#000") {
  pen.save();
  pen.translate(x, y);
  pen.rotate(turn);
  pen.fillStyle = color;
  pen.beginPath();
  const [inner, outer] = [Math.asin(0.5 / 1.5), Math.asin(0.5 / 2.5)];
  pen.arc(0, 0, 2.5 * gap, outer, 2 * Math.PI - outer);
  pen.arc(0, 0, 1.5 * gap, 2 * Math.PI - inner, inner, true);
  pen.closePath();
  pen.fill();
  pen.restore();
}

const PICTURES: Record<TestName, (pen: Pen, iris: HTMLImageElement) => void> = {
  sharpness(pen) {
    [[150, 236, 38], [292, 256, 21], [376, 268, 12], [424, 274, 6]].forEach(([x, y, gap], i) => ring(pen, x, y, gap, [0, 2.36, -1.57, 3.14][i]));
  },
  far(pen) {
    // A screen at the end of a room.
    pen.strokeStyle = "#38625f";
    pen.lineWidth = 7;
    pen.beginPath();
    for (const [x, y] of [[40, 70], [472, 70], [472, 442], [40, 442]]) {
      pen.moveTo(x, y);
      pen.lineTo(256 + (x - 256) * 0.36, 250 + (y - 250) * 0.36);
    }
    pen.stroke();
    pen.fillStyle = "#dbe4e7";
    pen.fillRect(178, 185, 156, 134);
    pen.fillStyle = "#fff";
    pen.fillRect(200, 200, 112, 78);
    pen.strokeStyle = INK;
    pen.strokeRect(200, 200, 112, 78);
    ring(pen, 256, 239, 11, -0.785);
  },
  glasses(pen) {
    pen.strokeStyle = INK;
    pen.lineWidth = 20;
    pen.fillStyle = "#dbe4e7";
    for (const x of [152, 360]) {
      pen.beginPath();
      pen.ellipse(x, 266, 82, 74, 0, 0, 2 * Math.PI);
      pen.fill();
      pen.stroke();
    }
    pen.beginPath();
    pen.arc(256, 262, 26, Math.PI * 1.08, Math.PI * 1.92);
    pen.moveTo(72, 250);
    pen.quadraticCurveTo(44, 226, 38, 190);
    pen.moveTo(440, 250);
    pen.quadraticCurveTo(468, 226, 474, 190);
    pen.stroke();
  },
  lens(pen) {
    // One of a pair of reading glasses, with its number.
    pen.strokeStyle = "#a8201a";
    pen.lineWidth = 22;
    pen.fillStyle = "#dbe4e7";
    pen.beginPath();
    pen.ellipse(256, 262, 158, 132, 0, 0, 2 * Math.PI);
    pen.fill();
    pen.stroke();
    pen.beginPath();
    pen.moveTo(98, 226);
    pen.lineTo(34, 196);
    pen.moveTo(414, 226);
    pen.lineTo(478, 196);
    pen.stroke();
    pen.fillStyle = INK;
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.font = `700 96px ${getComputedStyle(document.body).fontFamily}`;
    pen.fillText("+2.50", 256, 268);
  },
  tint(pen) {
    pen.fillStyle = TINTS.red;
    pen.fillRect(0, 0, SIZE / 2, SIZE);
    pen.fillStyle = TINTS.green;
    pen.fillRect(SIZE / 2, 0, SIZE / 2, SIZE);
    [[128, 256], [384, 256]].forEach(([x, y], i) => ring(pen, x + (i ? -10 : 10), y, 27, [1.57, 3.14][i]));
  },
  close(pen) {
    // A page held right in front of an eye.
    pen.fillStyle = "#dbe4e7";
    pen.fillRect(0, 0, SIZE, SIZE);
    pen.save();
    pen.translate(330, 256);
    pen.transform(1, -0.16, 0, 1, 0, 0);
    pen.fillStyle = "#fff";
    pen.fillRect(-84, -150, 168, 300);
    pen.fillStyle = "#000";
    for (let i = 0; i < 7; i++) pen.fillRect(-58, -112 + 34 * i, i === 6 ? 62 : 116, 12);
    pen.restore();
    pen.strokeStyle = INK;
    pen.lineWidth = 16;
    pen.fillStyle = "#fff";
    pen.beginPath();
    pen.arc(96, 256, 92, -1.1, 1.1);
    pen.stroke();
    pen.fillStyle = "#38625f";
    pen.beginPath();
    pen.ellipse(180, 256, 15, 42, 0, 0, 2 * Math.PI);
    pen.fill();
  },
  lines(pen) {
    pen.translate(256, 256);
    for (let i = 0; i < 24; i++) {
      const near = Math.abs(Math.sin((i * Math.PI) / 12));
      pen.strokeStyle = `rgb(0 0 0 / ${0.35 + 0.65 * (1 - near) ** 2})`;
      pen.lineWidth = 5 + 7 * (1 - near) ** 2;
      pen.beginPath();
      pen.moveTo(56, 0);
      pen.lineTo(186, 0);
      pen.stroke();
      pen.rotate(Math.PI / 12);
    }
  },
  reading(pen) {
    pen.fillStyle = "#000";
    pen.textAlign = "center";
    const font = getComputedStyle(document.body).fontFamily;
    ["The old boat", "came back to the", "harbor just before", "it got dark. My sister put", "three warm loaves of bread on the"].forEach((text, i) => {
      pen.font = `${[70, 54, 42, 32, 24][i]}px ${font}`;
      pen.fillText(text, 256, [164, 230, 286, 334, 372][i]);
    });
  },
  pinhole(pen) {
    pen.fillStyle = INK;
    pen.fillRect(0, 0, SIZE, SIZE);
    const glow = pen.createRadialGradient(256, 256, 60, 256, 256, 150);
    glow.addColorStop(0, "rgb(255 255 255 / 0.5)");
    glow.addColorStop(1, "rgb(255 255 255 / 0)");
    pen.fillStyle = glow;
    pen.fillRect(0, 0, SIZE, SIZE);
    pen.fillStyle = "#fff";
    pen.beginPath();
    pen.arc(256, 256, 74, 0, 2 * Math.PI);
    pen.fill();
    ring(pen, 256, 256, 17, 1.57);
  },
  contrast(pen) {
    pen.fillStyle = "#bcbcbc";
    pen.fillRect(0, 0, SIZE, SIZE);
    [[158, 176, 1], [340, 176, 0.42], [158, 344, 0.16], [340, 344, 0.06]].forEach(([x, y, strength], i) => ring(pen, x, y, 29, 1.57 * i, `rgb(0 0 0 / ${strength})`));
  },
  color(pen) {
    pen.fillStyle = "#000";
    pen.fillRect(0, 0, SIZE, SIZE);
    for (const { x, y, radius, rgb } of makePlate({ axis: "protan", step: 0.08, direction: 2, roll: dice(4) })) {
      pen.fillStyle = `rgb(${rgb.map((code) => Math.min(255, 1.35 * code)).join(" ")})`;
      pen.beginPath();
      pen.arc(256 + 0.96 * SIZE * x, 256 - 0.96 * SIZE * y, 0.96 * SIZE * radius, 0, 2 * Math.PI);
      pen.fill();
    }
  },
  grid(pen) {
    pen.strokeStyle = "#000";
    pen.lineWidth = 5;
    // Lines bend around a spot near the middle, as they do over a swollen macula.
    const bend = (x: number, y: number): [number, number] => {
      const [dx, dy] = [x - 292, y - 222];
      const push = 26 * Math.exp(-(dx * dx + dy * dy) / 5200);
      const far = Math.hypot(dx, dy) || 1;
      return [x + (push * dx) / far, y + (push * dy) / far];
    };
    for (let at = 0; at <= SIZE; at += 42.6) {
      for (const across of [true, false]) {
        pen.beginPath();
        for (let along = 0; along <= SIZE; along += 6) pen.lineTo(...(across ? bend(along, at) : bend(at, along)));
        pen.stroke();
      }
    }
    pen.fillStyle = "#000";
    pen.beginPath();
    pen.arc(256, 256, 11, 0, 2 * Math.PI);
    pen.fill();
  },
  field(pen) {
    pen.fillStyle = "#646464";
    pen.fillRect(0, 0, SIZE, SIZE);
    for (const [x, y] of spotsFor("right")) {
      const lost = y > 2 && x < 12 && Math.hypot(x, y) > 8;
      pen.fillStyle = lost ? "#7a7a7a" : "#fff";
      pen.beginPath();
      pen.arc(256 + 8.6 * x, 256 - 8.6 * y, lost ? 5 : 10, 0, 2 * Math.PI);
      pen.fill();
    }
    pen.strokeStyle = "#fff";
    pen.lineWidth = 6;
    pen.beginPath();
    pen.moveTo(236, 256);
    pen.lineTo(276, 256);
    pen.moveTo(256, 236);
    pen.lineTo(256, 276);
    pen.stroke();
  },
  bent(pen) {
    pen.fillStyle = "rgb(142 142 142)";
    pen.fillRect(0, 0, SIZE, SIZE);
    const { pixels, size } = drawCircle({ radius: 128, bend: 11, thickness: 21, turn: 0.4, roll: dice(3) });
    pen.putImageData(new ImageData(pixels, size, size), 256 - size / 2, 256 - size / 2);
  },
  dry(pen, iris) {
    pen.fillStyle = "#e0b48c";
    pen.fillRect(0, 0, SIZE, SIZE);
    const lids = new Path2D("M52 268C140 120 372 120 460 268C372 396 140 396 52 268Z");
    pen.save();
    pen.clip(lids);
    pen.fillStyle = "#fff";
    pen.fillRect(0, 0, SIZE, SIZE);
    pen.drawImage(iris, 146, 146, 220, 220);
    pen.restore();
    pen.strokeStyle = INK;
    pen.lineWidth = 14;
    pen.stroke(lids);
  },
};

export function paint(name: TestName, iris: HTMLImageElement): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  const pen = canvas.getContext("2d");
  if (!pen) return canvas;
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, SIZE, SIZE);
  PICTURES[name](pen, iris);
  return canvas;
}

/** The engraving on a lens's handle. */
export function engrave(text: string): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [256, 128];
  const pen = canvas.getContext("2d");
  if (!pen) return canvas;
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, 256, 128);
  pen.fillStyle = "#000";
  pen.font = `700 84px ${getComputedStyle(document.body).fontFamily}`;
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillText(text, 128, 68);
  return canvas;
}
