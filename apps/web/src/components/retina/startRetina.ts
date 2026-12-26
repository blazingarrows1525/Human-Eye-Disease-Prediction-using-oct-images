import { buildProgram, findUniforms, loadTexture, runStage } from "../webgl";
import { LAYERS, middleOf, TALLER } from "./layers";
import { ACROSS, BACK, FOCAL, FRAGMENT, FRONT_POINTS, SIDE_POINTS, TOP_POINTS, VERTEX } from "./shaders";

export type Sickness = "drusen" | "wet" | "swollen";

export interface View {
  sickness: Sickness | null;
  /** 0 is the whole block and 1 is pulled apart. */
  apart: number;
}

interface Options {
  canvas: HTMLCanvasElement;
  /** One for each layer, placed beside it. */
  labels: HTMLElement[];
  view: () => View;
  /** Off for people who asked for less motion: nothing moves on its own, and changes are immediate. */
  sway: boolean;
  onReady: () => void;
  onFail: () => void;
}

const GAP = 0.27;

/** Two triangles between each point and the next, on a surface that is `wide` quads by `high`. */
function weave(first: number, wide: number, high: number, along: number, down: number): number[] {
  const list: number[] = [];
  for (let y = 0; y < high; y++) {
    for (let x = 0; x < wide; x++) {
      const at = first + x * along + y * down;
      list.push(at, at + along, at + down, at + down, at + along, at + along + down);
    }
  }
  return list;
}

export function startRetina({ canvas, labels, view, sway, onReady, onFail }: Options): () => void {
  const context = canvas.getContext("webgl2", { alpha: false, antialias: true, powerPreference: "high-performance" });
  const built = context && buildProgram(context, FRAGMENT, VERTEX);
  if (!context || !built) {
    onFail();
    return () => {};
  }
  const gl = context;
  const program = built;
  const at = findUniforms(gl, program, ["uTurn", "uShift", "uAspect", "uDistance", "uGap", "uDrusen", "uWet", "uSwollen", "uPhoto"]);
  const tops = weave(0, ACROSS, BACK, 1, ACROSS + 1);
  const front = weave(TOP_POINTS, ACROSS, 1, 2, 1);
  const sides = [0, SIDE_POINTS].flatMap((offset) => weave(TOP_POINTS + FRONT_POINTS + offset, BACK, 1, 2, 1));

  let photo: WebGLTexture | null = null;
  let ready = false;
  const now = { drusen: 0, wet: 0, swollen: 0, apart: 0 };
  const turn = { x: 0.4, y: 0.44, held: null as { x: number; y: number } | null };
  const spin = { x: turn.x, y: turn.y };

  function onDown(event: PointerEvent) {
    turn.held = { x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  }
  function onMove(event: PointerEvent) {
    if (!turn.held) return;
    turn.x = Math.max(-0.95, Math.min(0.95, turn.x + (event.clientX - turn.held.x) * 0.006));
    turn.y = Math.max(0.16, Math.min(1.1, turn.y + (event.clientY - turn.held.y) * 0.004));
    turn.held = { x: event.clientX, y: event.clientY };
  }
  function onUp() {
    turn.held = null;
  }

  function draw(time: number, dt: number, aspect: number, isNew: (...numbers: number[]) => boolean) {
    const { sickness, apart } = view();
    const ease = (speed: number) => (sway ? 1 - Math.exp(-dt * speed) : 1);
    for (const key of ["drusen", "wet", "swollen"] as const) now[key] += ((sickness === key ? 1 : 0) - now[key]) * ease(2.6);
    now.apart += (apart - now.apart) * ease(6);
    const swing = sway && !turn.held ? 0.09 * Math.sin(time / 3400) : 0;
    spin.x += (turn.x + swing - spin.x) * ease(9);
    spin.y += (turn.y - spin.y) * ease(9);
    if (!isNew(spin.x, spin.y, now.drusen, now.wet, now.swollen, now.apart)) return;

    // Stand far enough back for the block to fit, with room for the labels once it opens.
    const tall = aspect < 1;
    const across = tall ? 2.3 + 1.6 * now.apart : 2.7 + 0.9 * now.apart;
    const upright = 1.5 + 1.15 * now.apart;
    const distance = Math.max((FOCAL * across) / (2 * aspect), (FOCAL * upright) / 2) + 0.55;
    const shiftX = tall ? -0.3 * now.apart : 0;
    const gap = GAP * now.apart;

    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, photo);
    gl.uniform1i(at.uPhoto, 0);
    gl.uniform2f(at.uTurn, spin.x, spin.y);
    gl.uniform2f(at.uShift, shiftX, 0);
    gl.uniform1f(at.uAspect, aspect);
    gl.uniform1f(at.uDistance, distance);
    gl.uniform1f(at.uGap, gap);
    gl.uniform1f(at.uDrusen, now.drusen);
    gl.uniform1f(at.uWet, now.wet);
    gl.uniform1f(at.uSwollen, now.swollen);
    // Closed, only the surface shows: the other tops touch the layer above.
    gl.drawElementsInstanced(gl.TRIANGLES, tops.length, gl.UNSIGNED_SHORT, 0, now.apart > 0.004 ? LAYERS.length : 1);
    gl.drawElementsInstanced(gl.TRIANGLES, front.length + sides.length, gl.UNSIGNED_SHORT, tops.length * 2, LAYERS.length);

    const [cosX, sinX, cosY, sinY] = [Math.cos(spin.x), Math.sin(spin.x), Math.cos(spin.y), Math.sin(spin.y)];
    labels.forEach((label, index) => {
      const height = ((middleOf(index) - 90) * TALLER) / 3000 + gap * (3 - index);
      // The corner that reaches farthest right.
      const [x, z] = [1, spin.x > 0 ? 0.5 : -0.5];
      const right = cosX * x + sinX * z;
      const toward = cosX * z - sinX * x;
      const up = cosY * height - sinY * toward;
      const away = distance - (sinY * height + cosY * toward);
      const left = (0.5 + (FOCAL * right) / (2 * aspect * away) + shiftX / 2) * canvas.clientWidth;
      const top = (0.5 - (FOCAL * up) / (2 * away)) * canvas.clientHeight;
      label.style.transform = `translate(${left.toFixed(1)}px, ${top.toFixed(1)}px)`;
      label.style.opacity = Math.max(0, Math.min(1, now.apart * 2.5 - 1)).toFixed(2);
    });
    if (!ready) {
      ready = true;
      onReady();
    }
  }

  async function load() {
    gl.activeTexture(gl.TEXTURE0);
    photo = await loadTexture(gl, "/eye/fundus.webp");
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([...tops, ...front, ...sides]), gl.STATIC_DRAW);
  }

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  const stop = runStage({ canvas, gl, load, draw, onFail });
  return () => {
    stop();
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    gl.deleteTexture(photo);
    gl.deleteProgram(program);
  };
}
