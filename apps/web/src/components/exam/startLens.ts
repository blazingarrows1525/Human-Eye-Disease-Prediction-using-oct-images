import { buildProgram, findUniforms, makeTexture, runStage } from "../webgl";

/**
 * A glowing eye chart seen by a short-sighted eye, and a real trial lens that brings it into focus.
 *
 * Distances are in half-heights of the picture, y up. The chart stands at z = 0 and the lens floats in front of it. Rays
 * bend at both faces of the glass, a little differently for each color. The lens curves inward, as lenses for short sight
 * do, so it makes the letters slightly smaller. Trial lenses of that kind have a red rim.
 */
const FRAGMENT = `#version 300 es
precision highp float;

uniform vec2 uRes, uTilt;
uniform vec3 uLens;
uniform float uAspect, uRadius, uBlur, uTime, uShown;
uniform sampler2D uChart, uTag;
out vec4 fragment;

const float CAMERA = 3.4, HOLLOW = 0.30;
const int TAPS = 44;
const vec3 GLOW = vec3(1.0, 0.965, 0.90);

float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float ink(vec2 p, float lod) {
  vec2 uv = 0.5 + 0.5 * p / vec2(uAspect, 1.0);
  float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
  return inside * textureLod(uChart, uv, lod).r;
}

/** Every point of light becomes a disc the shape of the pupil, slightly brighter at its edge. */
float defocused(vec2 p, float radius) {
  // Most of the picture is dark, so look around coarsely before doing the full sum.
  vec2 near = vec2(0.7 * radius, -0.7 * radius);
  float coarse = log2(radius * 768.0);
  if (ink(p, coarse) + ink(p + near.xx, coarse) + ink(p + near.xy, coarse) + ink(p + near.yx, coarse) + ink(p + near.yy, coarse) < 0.001) return 0.0;
  float lod = max(0.0, log2(radius * uRes.y / 11.0));
  float turn = 6.2832 * hash(gl_FragCoord.xy);
  float sum = 0.0, total = 0.0;
  for (int i = 0; i < TAPS; i++) {
    float r = sqrt((float(i) + 0.5) / float(TAPS));
    float a = float(i) * 2.39996 + 0.35 * turn;
    float weight = 0.75 + 0.6 * r * r * r;
    sum += weight * ink(p + radius * r * vec2(cos(a), sin(a)), lod);
    total += weight;
  }
  return sum / total;
}

vec2 toChart(vec3 from, vec3 ray) { return (from + ray * (-from.z / min(ray.z, -0.05))).xy; }

/** The dark room as the glass and metal mirror it: a tall window behind the viewer, and the chart itself. */
vec3 room(vec3 from, vec3 d) {
  vec3 col = vec3(0.012, 0.018, 0.021) * (1.5 + d.y);
  if (d.z > 0.02) {
    vec2 w = mat2(0.985, -0.17, 0.17, 0.985) * (d.xy / d.z - vec2(-0.85, 1.0));
    vec2 edge = abs(w) - vec2(0.42, 0.62);
    float pane = smoothstep(0.06, -0.04, max(edge.x, edge.y));
    float bars = smoothstep(0.015, 0.05, abs(w.x)) * smoothstep(0.015, 0.05, abs(w.y + 0.08));
    col += vec3(0.70, 0.88, 1.0) * pane * bars * 1.5;
  } else {
    col += GLOW * 0.9 * ink(toChart(from, d), 4.5);
  }
  return col;
}

float capsule(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

void main() {
  vec2 px = (2.0 * gl_FragCoord.xy - uRes) / uRes.y;
  vec3 ro = vec3(0, 0, CAMERA);
  vec3 rd = normalize(vec3(px, 0.0) - ro);
  vec3 col = GLOW * defocused(px, uBlur);

  vec3 n = normalize(vec3(uTilt, 1.0));
  vec3 t = normalize(cross(vec3(0, 1, 0), n)), b = cross(n, t);
  mat3 frame = mat3(t, b, n);
  vec3 hit = ro + rd * (dot(uLens - ro, n) / dot(rd, n));
  vec2 q = vec2(dot(hit - uLens, t), dot(hit - uLens, b));
  float r = length(q), pixel = 2.4 / uRes.y;
  vec2 out2 = q / max(r, 1e-4);

  // The tag a trial lens is held by, with its strength engraved.
  const vec2 DOWN = vec2(0.5, -0.866);
  float tag = capsule(q, DOWN * uRadius * 1.0, DOWN * uRadius * 1.52) - uRadius * 0.155;
  float rim = uRadius * 0.045;
  float glass = smoothstep(pixel, -pixel, r - uRadius);
  if (tag < pixel) {
    vec2 across = vec2(-DOWN.y, DOWN.x);
    vec2 on = vec2(dot(q, DOWN) / uRadius - 1.33, dot(q, across) / uRadius);
    vec2 uv = vec2(0.5 + on.x / 0.52, 0.5 + on.y / 0.24);
    float cut = texture(uTag, uv).r * step(abs(uv.x - 0.5), 0.5) * step(abs(uv.y - 0.5), 0.5);
    float bevel = smoothstep(0.0, uRadius * 0.05, -tag);
    vec3 face = frame * normalize(vec3(out2 * (1.0 - bevel) * 1.2 + 0.05 * (hash(floor(q * 900.0)) - 0.5), 1.0));
    vec3 paint = vec3(0.36, 0.020, 0.012) * (0.30 + 0.9 * max(dot(face, normalize(vec3(-0.6, 0.9, 0.9))), 0.0));
    vec3 metal = paint + 0.35 * room(hit, reflect(rd, face));
    metal = mix(metal, vec3(0.78, 0.74, 0.70), 0.9 * cut);
    col = mix(col, metal, smoothstep(pixel, -pixel, tag) * uShown);
  }

  if (r < uRadius + pixel) {
    // Both faces curve inward, more steeply toward the edge.
    vec2 slope = -HOLLOW * q * (1.0 + 0.55 * pow(r / uRadius, 4.0));
    vec3 front = frame * normalize(vec3(slope, 1.0)), rear = frame * normalize(vec3(-slope, 1.0));
    vec3 seen;
    for (int i = 0; i < 3; i++) {
      float index = 1.485 + 0.022 * float(i);
      vec3 bent = refract(refract(rd, front, 1.0 / index), rear, index);
      seen[i] = ink(toChart(hit, bent), 0.0);
    }
    vec3 mirrored = reflect(rd, front);
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, front), 0.0), 5.0);
    vec3 inside = GLOW * seen * 0.97 + room(hit, mirrored) * fresnel * 2.4 * vec3(0.75, 1.0, 0.92);
    // Seen edge-on, the glass gathers the light of the chart.
    float edge = smoothstep(uRadius * 0.86, uRadius, r);
    inside = mix(inside, vec3(0.10, 0.17, 0.16) * (0.4 + 2.0 * ink(px - out2 * 0.12, 5.0)), 0.75 * edge * edge);
    col = mix(col, inside, glass * uShown);
  }

  float ring = abs(r - uRadius - rim * 0.6) - rim;
  if (ring < pixel) {
    float s = clamp((r - uRadius - rim * 0.6) / rim, -1.0, 1.0);
    vec3 round = frame * normalize(vec3(out2 * s, sqrt(max(1.0 - s * s, 0.02))));
    vec3 paint = vec3(0.42, 0.024, 0.014) * (0.18 + 1.1 * max(dot(round, normalize(vec3(-0.6, 0.9, 0.9))), 0.0));
    float shine = pow(max(dot(reflect(rd, round), normalize(vec3(-0.75, 1.0, 0.75))), 0.0), 26.0);
    vec3 metal = paint + 0.42 * room(hit, reflect(rd, round)) * smoothstep(1.0, 0.8, abs(s)) + vec3(1.0, 0.93, 0.88) * 0.55 * shine;
    metal += GLOW * 0.22 * ink(px - out2 * 0.10, 5.0) * smoothstep(0.2, -1.0, s);
    col = mix(col, metal, smoothstep(pixel, -pixel, ring) * uShown);
  }

  col = pow(max(col, 0.0), vec3(1.0 / 2.2));
  col += (hash(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) * 0.02;
  fragment = vec4(col, 1);
}`;

export interface ChartRow {
  text: string;
  /** Letter height, as a share of the picture's height, with the words beside the chart or below it. */
  wide: number;
  tall: number;
}

/** Where the chart sits: the middle of its rows, as fractions of the picture from its top left corner. */
export interface ChartPlace {
  x: number;
  y: number;
}

interface Options {
  canvas: HTMLCanvasElement;
  rows: ChartRow[];
  place: { wide: ChartPlace; tall: ChartPlace };
  /** Without this, the lens rests on the chart until the visitor moves it. */
  wander: boolean;
  onReady: () => void;
  onFail: () => void;
}

function writeChart(rows: ChartRow[], place: ChartPlace, wide: boolean, aspect: number, family: string): HTMLCanvasElement {
  const page = document.createElement("canvas");
  page.height = 1536;
  page.width = Math.min(4096, Math.round(page.height * aspect));
  const pen = page.getContext("2d");
  if (!pen) return page;
  const write = (size: number) => {
    // The font's capitals are 0.72 of its size.
    pen.font = `${size / 0.72}px ${family}`;
    pen.letterSpacing = `${(0.16 * size).toFixed(1)}px`;
  };
  const wanted = rows.map((row) => (wide ? row.wide : row.tall) * page.height);
  const widest = Math.max(
    ...rows.map((row, i) => {
      write(wanted[i]);
      return pen.measureText(row.text).width;
    }),
  );
  const room = 1.9 * Math.min(place.x, 1 - place.x) * page.width;
  const sizes = wanted.map((size) => size * Math.min(1, room / widest));
  const gap = (size: number) => 0.42 * size;
  const height = sizes.reduce((sum, size) => sum + size + gap(size), 0);
  pen.fillStyle = "#000";
  pen.fillRect(0, 0, page.width, page.height);
  pen.fillStyle = "#fff";
  pen.textAlign = "center";
  pen.textBaseline = "alphabetic";
  let y = place.y * page.height - height / 2;
  rows.forEach((row, i) => {
    write(sizes[i]);
    y += sizes[i];
    pen.fillText(row.text, place.x * page.width + 0.08 * sizes[i], y);
    y += gap(sizes[i]);
  });
  return page;
}

function engrave(family: string): HTMLCanvasElement {
  const plate = document.createElement("canvas");
  [plate.width, plate.height] = [256, 118];
  const pen = plate.getContext("2d");
  if (!pen) return plate;
  pen.fillRect(0, 0, 256, 118);
  pen.fillStyle = "#fff";
  pen.font = `64px ${family}`;
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillText("- 2.00", 128, 62);
  return plate;
}

export function startLens({ canvas, rows, place, wander, onReady, onFail }: Options): () => void {
  const context = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
  const built = context && buildProgram(context, FRAGMENT);
  if (!context || !built) {
    onFail();
    return () => {};
  }
  const gl = context;
  const program = built;
  const at = findUniforms(gl, program, [
    "uRes", "uTilt", "uLens", "uAspect", "uRadius", "uBlur", "uTime", "uShown", "uChart", "uTag",
  ]);
  const family = getComputedStyle(document.documentElement).getPropertyValue("--font-optician");

  // The words stand next to the chart here, and below it elsewhere: the `beside:` rule in globals.css.
  const beside = window.matchMedia("(min-width: 64rem), (min-width: 40rem) and (max-height: 640px)");
  let chart: WebGLTexture | null = null;
  let tag: WebGLTexture | null = null;
  let written = 0;
  let opened = 0;
  const aim = { x: 0, y: 0, moved: -Infinity };
  const lens = { x: 0, y: 0, vx: 0, vy: 0 };

  function onPointer(event: PointerEvent) {
    const box = canvas.getBoundingClientRect();
    if (event.clientY < box.top || event.clientY > box.bottom) return;
    aim.x = (2 * (event.clientX - box.left) - box.width) / box.height;
    aim.y = (box.height - 2 * (event.clientY - box.top)) / box.height;
    aim.moved = performance.now();
  }

  function draw(now: number, dt: number, aspect: number, isNew: (...numbers: number[]) => boolean) {
    const wide = beside.matches;
    const middle = wide ? place.wide : place.tall;
    const shape = wide ? aspect : -aspect;
    if (Math.abs(shape / written - 1) > 0.01 || !chart) {
      gl.activeTexture(gl.TEXTURE0);
      gl.deleteTexture(chart);
      chart = makeTexture(gl, writeChart(rows, middle, wide, aspect, family));
      if (!written) {
        lens.x = (2 * middle.x - 1) * aspect + 0.5;
        lens.y = 1 - 2 * middle.y;
        onReady();
      }
      written = shape;
    }
    opened += dt;

    const seconds = now / 1000;
    const alone = now - aim.moved > 6000;
    // Left alone, the lens reads along the rows.
    const goalX = alone ? (2 * middle.x - 1) * aspect + (wander ? Math.min(0.62, aspect * 0.5) * Math.sin(seconds * 0.42) : 0) : aim.x;
    const goalY = alone ? 1 - 2 * middle.y - 0.18 + (wander ? 0.3 * Math.sin(seconds * 0.67 + 0.8) : 0) : aim.y;
    const pull = alone ? 5 : 90;
    const drag = alone ? 4.5 : 17;
    const steps = Math.ceil(dt / 0.008);
    for (let i = 0; i < steps; i++) {
      const h = dt / steps;
      lens.vx += ((goalX - lens.x) * pull - lens.vx * drag) * h;
      lens.vy += ((goalY - lens.y) * pull - lens.vy * drag) * h;
      lens.x += lens.vx * h;
      lens.y += lens.vy * h;
    }

    const settle = 1 - (1 - Math.min(1, opened / 1.8)) ** 3;
    const lean = (v: number) => Math.max(-0.5, Math.min(0.5, v * 0.16));
    const tilt = { x: lean(lens.vx) + 0.1 + (wander ? 0.05 * Math.sin(seconds * 0.8) : 0), y: lean(lens.vy) - 0.08 };
    // Drives the film grain, which keeps still for people who asked for less motion.
    const grain = wander ? seconds % 1000 : 0;
    if (!isNew(lens.x, lens.y, tilt.x, tilt.y, settle, grain)) return;
    gl.useProgram(program);
    [chart, tag].forEach((texture, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    });
    gl.uniform1i(at.uChart, 0);
    gl.uniform1i(at.uTag, 1);
    gl.uniform2f(at.uRes, canvas.width, canvas.height);
    gl.uniform1f(at.uAspect, aspect);
    gl.uniform3f(at.uLens, lens.x * 0.72, lens.y * 0.72, 0.95);
    gl.uniform2f(at.uTilt, tilt.x, tilt.y);
    gl.uniform1f(at.uRadius, wide ? 0.31 : 0.225);
    gl.uniform1f(at.uBlur, 0.004 + 0.038 * settle);
    gl.uniform1f(at.uTime, grain);
    gl.uniform1f(at.uShown, Math.min(1, opened / 0.8));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  async function load() {
    await document.fonts.load(`40px ${family}`);
    gl.activeTexture(gl.TEXTURE1);
    tag = makeTexture(gl, engrave(family));
  }

  window.addEventListener("pointermove", onPointer, { passive: true });
  window.addEventListener("pointerdown", onPointer, { passive: true });
  const stop = runStage({ canvas, gl, load, draw, onFail });
  return () => {
    stop();
    window.removeEventListener("pointermove", onPointer);
    window.removeEventListener("pointerdown", onPointer);
    gl.deleteTexture(chart);
    gl.deleteTexture(tag);
    gl.deleteProgram(program);
  };
}
