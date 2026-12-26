import { buildProgram, findUniforms, loadTexture, runStage } from "../webgl";
import { FRAGMENT } from "./shader";
import { viewAt, type View } from "./timeline";

const UNIFORMS = [
  "uRes", "uLight", "uCentre", "uGaze", "uTime", "uFocus", "uEyeOn", "uZoom", "uPupil", "uRetinaOn", "uElevation",
  "uDistance", "uLookY", "uAmbient", "uSpot", "uSweep", "uSweepOn", "uRise", "uFloor", "uIris", "uFundus", "uSlice",
] as const;

interface Options {
  canvas: HTMLCanvasElement;
  progress: () => number;
  /** Called after every drawn frame so text and labels move in step with the picture. */
  onFrame: (view: View, aspect: number, light: readonly [number, number], shown: number) => void;
  onFail: () => void;
}

/** Runs the scene until the returned function is called. Draws only while the canvas is on screen. */
export function startScene({ canvas, progress, onFrame, onFail }: Options): () => void {
  const context = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
  const built = context && buildProgram(context, FRAGMENT);
  if (!context || !built) {
    onFail();
    return () => {};
  }
  const gl = context;
  const program = built;
  const at = findUniforms(gl, program, UNIFORMS);

  let stopped = false;
  let textures: WebGLTexture[] = [];
  let shown = progress();
  let opened = 0;

  // The visitor's cursor is the lamp. Until it moves (or on a touch screen) the lamp wanders by itself.
  const aim = { x: 0, y: 0, moved: -Infinity };
  const lamp = { x: 1.6, y: 0.8 };
  const eye = { pupil: 0.52, gazeX: 0, gazeY: 0, dartX: 0, dartY: 0, nextDart: 0 };

  function onPointer(event: PointerEvent) {
    const box = canvas.getBoundingClientRect();
    aim.x = (2 * (event.clientX - box.left) - box.width) / box.height;
    aim.y = (box.height - 2 * (event.clientY - box.top)) / box.height;
    aim.moved = performance.now();
  }

  function moveLamp(view: View, aspect: number, now: number, dt: number) {
    const seconds = now / 1000;
    const wandering = now - aim.moved > 6000;
    const reach = view.retinaOn > 0 ? Math.min(0.62, aspect * 0.8) : 0.62;
    const goalX = wandering ? view.centre[0] + reach * Math.sin(seconds * 0.55) : aim.x;
    const goalY = wandering ? view.centre[1] + 0.3 * Math.sin(seconds * 0.83 + 1) : aim.y;
    const follow = 1 - Math.exp(-dt * (wandering ? 1.6 : 9));
    lamp.x += (goalX - lamp.x) * follow;
    lamp.y += (goalY - lamp.y) * follow;

    // Pupils close fast and open slowly.
    const dx = (lamp.x - view.centre[0]) / view.zoom;
    const dy = (lamp.y - view.centre[1]) / view.zoom;
    const glare = Math.exp(-(dx * dx + dy * dy) / 0.42);
    const goal = Math.max(0.52 - 0.29 * glare, 0.6 * view.dive) + 0.006 * Math.sin(seconds * 1.9) * Math.sin(seconds * 0.7);
    eye.pupil += (goal - eye.pupil) * (1 - Math.exp(-dt * (goal < eye.pupil ? 5.5 : 1.5)));

    if (seconds > eye.nextDart) {
      eye.nextDart = seconds + 0.7 + Math.random() * 2.4;
      eye.dartX = (Math.random() - 0.5) * 0.05;
      eye.dartY = (Math.random() - 0.5) * 0.035;
    }
    const steady = 1 - view.dive;
    const look = 1 - Math.exp(-dt * 11);
    eye.gazeX += ((Math.max(-0.13, Math.min(0.13, dx * 0.12)) + eye.dartX) * steady - eye.gazeX) * look;
    eye.gazeY += ((Math.max(-0.1, Math.min(0.1, -dy * 0.12)) + eye.dartY) * steady - eye.gazeY) * look;
  }

  function draw(now: number, dt: number, aspect: number) {
    shown += (progress() - shown) * (1 - Math.exp(-dt * 7));
    opened += dt;
    const view = viewAt(shown, aspect);
    moveLamp(view, aspect, now, dt);
    const settle = Math.min(1, opened / 1.7);

    gl.useProgram(program);
    textures.forEach((texture, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    });
    gl.uniform1i(at.uIris, 0);
    gl.uniform1i(at.uFundus, 1);
    gl.uniform1i(at.uSlice, 2);
    gl.uniform2f(at.uRes, canvas.width, canvas.height);
    gl.uniform2f(at.uLight, lamp.x, lamp.y);
    gl.uniform2f(at.uCentre, view.centre[0], view.centre[1]);
    gl.uniform2f(at.uGaze, eye.gazeX, eye.gazeY);
    gl.uniform1f(at.uTime, (now / 1000) % 1000);
    gl.uniform1f(at.uFocus, 1 - Math.pow(1 - settle, 3));
    gl.uniform1f(at.uEyeOn, view.eyeOn * Math.min(1, opened / 0.7));
    gl.uniform1f(at.uZoom, view.zoom);
    gl.uniform1f(at.uPupil, eye.pupil);
    gl.uniform1f(at.uRetinaOn, view.retinaOn);
    gl.uniform1f(at.uElevation, view.elevation);
    gl.uniform1f(at.uDistance, view.distance);
    gl.uniform1f(at.uLookY, view.lookY);
    gl.uniform1f(at.uAmbient, view.ambient);
    gl.uniform1f(at.uSpot, view.spot);
    gl.uniform1f(at.uSweep, view.sweep);
    gl.uniform1f(at.uSweepOn, view.sweepOn);
    gl.uniform1f(at.uRise, view.rise);
    gl.uniform1f(at.uFloor, view.floor);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    onFrame(view, aspect, [lamp.x, lamp.y], shown);
  }

  async function load() {
    textures = await Promise.all([loadTexture(gl, "/eye/iris-1024.webp"), loadTexture(gl, "/eye/fundus.webp"), loadTexture(gl, "/eye/slice.webp")]);
    if (canvas.clientHeight * window.devicePixelRatio < 700) return;
    loadTexture(gl, "/eye/iris-2048.webp").then((sharp) => {
      if (stopped) return;
      gl.deleteTexture(textures[0]);
      textures[0] = sharp;
    }, () => {});
  }

  window.addEventListener("pointermove", onPointer, { passive: true });
  window.addEventListener("pointerdown", onPointer, { passive: true });
  const stop = runStage({ canvas, gl, load, draw, onFail });

  return () => {
    stopped = true;
    stop();
    window.removeEventListener("pointermove", onPointer);
    window.removeEventListener("pointerdown", onPointer);
    textures.forEach((texture) => gl.deleteTexture(texture));
    gl.deleteProgram(program);
  };
}
