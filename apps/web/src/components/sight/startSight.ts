import { buildProgram, loadTexture } from "../webgl";

/** How strongly each change to central vision shows, from 0 to 1. */
export interface Sight {
  bend: number;
  smudge: number;
  blur: number;
}

const PHOTO = "/eye/shopfront.webp";
const PHOTO_ASPECT = 16 / 9;

const FRAGMENT = `#version 300 es
precision highp float;

uniform vec2 uRes, uGaze, uCrop;
uniform float uBend, uSmudge, uBlur;
uniform sampler2D uPhoto;
out vec4 fragment;

const int TAPS = 28;

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

vec2 wobble(vec2 p) { return vec2(noise(p + 3.1), noise(p + 17.7)) - 0.5; }

void main() {
  vec2 stage = vec2(uRes.x / uRes.y, 1.0);
  // Measured from where the eye is looking, in heights of the picture. The damage sits on the retina, so it moves
  // with the gaze and not with the scene.
  vec2 p = (gl_FragCoord.xy / uRes - uGaze) * stage;
  float d = length(p);
  float macula = smoothstep(0.36, 0.02, d);

  vec2 bent = p + (wobble(p * 8.0 + 20.0) + 0.45 * wobble(p * 19.0 + 60.0)) * macula * uBend * 0.13;
  vec2 uv = (uGaze + bent / stage - 0.5) * uCrop + 0.5;

  vec3 seen = vec3(0.0);
  float reach = uBlur * macula * 0.024;
  for (int i = 0; i < TAPS; i++) {
    float turn = float(i) * 2.39996;
    vec2 tap = vec2(cos(turn), sin(turn)) * sqrt((float(i) + 0.5) / float(TAPS)) * reach;
    seen += pow(texture(uPhoto, uv + tap / stage * uCrop).rgb, vec3(2.2));
  }
  seen /= float(TAPS);

  float gray = dot(seen, vec3(0.2126, 0.7152, 0.0722));
  seen = mix(seen, mix(vec3(gray), vec3(0.36), 0.4), uBlur * macula * 0.75);

  float edge = 0.10 + 0.07 * (noise(p * 13.0 + 40.0) - 0.5);
  seen = mix(seen, vec3(0.020, 0.018, 0.016), smoothstep(edge + 0.08, edge - 0.05, d) * uSmudge * 0.97);
  fragment = vec4(pow(seen, vec3(1.0 / 2.2)), 1.0);
}`;

interface Options {
  canvas: HTMLCanvasElement;
  sight: () => Sight;
  /** Without this the gaze rests on the sign until the visitor moves it. */
  wander: boolean;
  onReady: () => void;
}

/** Shows the photo through a damaged macula until the returned function is called. */
export function startSight({ canvas, sight, wander, onReady }: Options): () => void {
  const context = canvas.getContext("webgl2", { alpha: false, antialias: false });
  const program = context && buildProgram(context, FRAGMENT);
  if (!context || !program) return () => {};
  const gl = context;
  const at = Object.fromEntries(
    ["uRes", "uGaze", "uCrop", "uBend", "uSmudge", "uBlur"].map((name) => [name, gl.getUniformLocation(program, name)]),
  );

  let stopped = false;
  let frame = 0;
  let onScreen = false;
  let photo: WebGLTexture | null = null;
  let last = 0;
  const now: Sight = { ...sight() };
  const gaze = { x: 0.42, y: 0.6 };
  const aim = { x: 0.42, y: 0.6, moved: -Infinity };

  function onPointer(event: PointerEvent) {
    const box = canvas.getBoundingClientRect();
    aim.x = (event.clientX - box.left) / box.width;
    aim.y = 1 - (event.clientY - box.top) / box.height;
    aim.moved = performance.now();
  }

  function draw(time: number) {
    frame = requestAnimationFrame(draw);
    const dt = Math.min((time - last) / 1000, 0.1);
    last = time;
    const fit = Math.min(window.devicePixelRatio || 1, 1.5);
    const width = Math.max(2, Math.round(canvas.clientWidth * fit));
    const height = Math.max(2, Math.round(canvas.clientHeight * fit));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    }

    // Until the visitor takes over, the gaze reads along the sign.
    const alone = wander && time - aim.moved > 5000;
    const goalX = alone ? 0.51 + 0.22 * Math.sin(time / 1700) : aim.x;
    const goalY = alone ? 0.59 + 0.02 * Math.sin(time / 900) : aim.y;
    const follow = 1 - Math.exp(-dt * (alone ? 3 : 14));
    gaze.x += (goalX - gaze.x) * follow;
    gaze.y += (goalY - gaze.y) * follow;
    const goal = sight();
    for (const key of ["bend", "smudge", "blur"] as const) now[key] += (goal[key] - now[key]) * (1 - Math.exp(-dt * 5));

    const stageAspect = width / height;
    gl.useProgram(program);
    gl.bindTexture(gl.TEXTURE_2D, photo);
    gl.uniform2f(at.uRes, width, height);
    gl.uniform2f(at.uGaze, gaze.x, gaze.y);
    gl.uniform2f(at.uCrop, Math.min(1, stageAspect / PHOTO_ASPECT), Math.min(1, PHOTO_ASPECT / stageAspect));
    gl.uniform1f(at.uBend, now.bend);
    gl.uniform1f(at.uSmudge, now.smudge);
    gl.uniform1f(at.uBlur, now.blur);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function run() {
    cancelAnimationFrame(frame);
    if (stopped || !photo || !onScreen || document.hidden) return;
    last = performance.now();
    frame = requestAnimationFrame(draw);
  }

  const watcher = new IntersectionObserver(
    ([entry]) => {
      onScreen = entry.isIntersecting;
      if (onScreen && !photo) {
        loadTexture(gl, PHOTO).then((texture) => {
          photo = texture;
          run();
          onReady();
        }, () => {});
      }
      run();
    },
    { rootMargin: "50% 0px" },
  );
  watcher.observe(canvas);
  document.addEventListener("visibilitychange", run);
  canvas.addEventListener("pointermove", onPointer, { passive: true });
  canvas.addEventListener("pointerdown", onPointer, { passive: true });
  gl.bindVertexArray(gl.createVertexArray());

  return () => {
    stopped = true;
    cancelAnimationFrame(frame);
    watcher.disconnect();
    document.removeEventListener("visibilitychange", run);
    canvas.removeEventListener("pointermove", onPointer);
    canvas.removeEventListener("pointerdown", onPointer);
    gl.deleteTexture(photo);
    gl.deleteProgram(program);
  };
}
