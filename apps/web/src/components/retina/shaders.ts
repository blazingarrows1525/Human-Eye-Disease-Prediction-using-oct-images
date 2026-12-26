import { LAYERS, TALLER } from "./layers";

/** The mesh, in quads: tops are ACROSS x BACK, and each wall is one quad high. */
export const ACROSS = 128;
export const BACK = 64;
export const TOP_POINTS = (ACROSS + 1) * (BACK + 1);
export const FRONT_POINTS = 2 * (ACROSS + 1);
export const SIDE_POINTS = 2 * (BACK + 1);
export const FOCAL = 2.6;

const float = (n: number) => n.toFixed(5);

/**
 * One unit is 3 mm. The block is 6 mm wide and 3 mm deep, cut through the center of sight at (0, 0).
 * Thicknesses are in micrometers. Zero height is the membrane that the pigment layer stands on.
 */
export const VERTEX = `#version 300 es
precision highp float;
precision highp int;

uniform vec2 uTurn, uShift;
uniform float uAspect, uDistance, uGap, uDrusen, uWet, uSwollen;
flat out int vLayer;
flat out int vSide;
out vec3 vAt, vNormal, vView;
out float vDepth, vThick, vFluid, vDeposit, vGap;

const float SCALE = ${float(TALLER / 3000)};
const float REST[7] = float[7](${LAYERS.map((layer) => float(layer.thickness)).join(", ")});

/** Where the deposits sit: x, z, radius and height. */
const vec4 DRUSEN[14] = vec4[14](
  vec4(-0.66, -0.01, 0.060, 48.0), vec4(-0.40, 0.00, 0.085, 82.0), vec4(-0.17, -0.02, 0.055, 46.0),
  vec4(0.09, 0.00, 0.080, 72.0), vec4(0.34, -0.01, 0.105, 95.0), vec4(0.62, 0.00, 0.060, 52.0),
  vec4(-0.52, -0.24, 0.080, 70.0), vec4(-0.20, -0.27, 0.070, 60.0), vec4(0.16, -0.25, 0.095, 85.0),
  vec4(0.50, -0.30, 0.070, 62.0), vec4(-0.34, -0.50, 0.080, 66.0), vec4(0.02, -0.52, 0.070, 58.0),
  vec4(0.34, -0.56, 0.080, 64.0), vec4(-0.06, -0.74, 0.060, 44.0)
);

float hill(vec2 p, vec2 middle, float radius) {
  vec2 d = (p - middle) / radius;
  return exp(-dot(d, d));
}

void column(vec2 p, out float thick[7], out float fluid, out float deposit) {
  float r = length(p);
  float swelling = uSwollen * exp(-r * r / 0.30);
  float pit = exp(-r * r / 0.036) * (1.0 - 0.8 * uSwollen) * (1.0 - 0.45 * uWet);
  float rim = exp(-pow((r - 0.40) / 0.22, 2.0));
  float inner = (1.0 - 0.95 * pit) * (1.0 + 0.3 * rim);

  deposit = 0.0;
  for (int i = 0; i < 14; i++) deposit += uDrusen * DRUSEN[i].w * hill(p, DRUSEN[i].xy, DRUSEN[i].z);
  float lump = 1.0 + 0.22 * sin(p.x * 21.0 + 1.0) * cos(p.y * 17.0) + 0.12 * sin(p.x * 43.0);
  deposit += uWet * 128.0 * lump * hill(p, vec2(0.16, -0.02), 0.27);
  fluid = uWet * (118.0 * hill(p, vec2(-0.27, -0.02), 0.24) + 46.0 * hill(p, vec2(0.55, -0.08), 0.15));

  // Nerve fibers run toward the optic nerve, on the left, and pile up on the way.
  thick[0] = REST[0] * inner * (1.0 + 0.55 * smoothstep(0.1, 1.0, -p.x));
  thick[1] = REST[1] * inner;
  thick[2] = REST[2] * inner + 48.0 * swelling + uWet * 16.0 * hill(p, vec2(0.1, 0.0), 0.4);
  thick[3] = REST[3] * (1.0 - 0.6 * pit) + 44.0 * swelling;
  thick[4] = (REST[4] + 46.0 * pit + 66.0 * swelling) * (1.0 - 0.0032 * min(deposit, 120.0)) + fluid;
  thick[5] = REST[5] + deposit;
  thick[6] = REST[6];
}

float topOf(vec2 p, int layer) {
  float thick[7];
  float fluid, deposit;
  column(p, thick, fluid, deposit);
  float height = 0.0;
  for (int i = layer; i < 6; i++) height += thick[i];
  return height;
}

void main() {
  int id = gl_VertexID, layer = gl_InstanceID;
  vec2 p;
  float down = 0.0;
  vec3 normal;
  if (id < ${TOP_POINTS}) {
    p = vec2(float(id % ${ACROSS + 1}) / ${float(ACROSS / 2)} - 1.0, -float(id / ${ACROSS + 1}) / ${float(BACK)});
    vSide = 0;
  } else if (id < ${TOP_POINTS + FRONT_POINTS}) {
    id -= ${TOP_POINTS};
    p = vec2(float(id / 2) / ${float(ACROSS / 2)} - 1.0, 0.0);
    down = float(id % 2);
    normal = vec3(0, 0, 1);
    vSide = 1;
  } else {
    id -= ${TOP_POINTS + FRONT_POINTS};
    float right = id < ${SIDE_POINTS} ? -1.0 : 1.0;
    id %= ${SIDE_POINTS};
    p = vec2(right, -float(id / 2) / ${float(BACK)});
    down = float(id % 2);
    normal = vec3(right, 0, 0);
    vSide = 2;
  }

  float thick[7];
  column(p, thick, vFluid, vDeposit);
  float top = 0.0;
  for (int i = layer; i < 6; i++) top += thick[i];
  if (vSide == 0) {
    float e = 0.008;
    normal = normalize(vec3(topOf(p - vec2(e, 0), layer) - topOf(p + vec2(e, 0), layer), 2.0 * e / SCALE,
                            topOf(p - vec2(0, e), layer) - topOf(p + vec2(0, e), layer)));
  }
  vLayer = layer;
  vThick = thick[layer];
  vDepth = down * vThick;
  vGap = uGap;
  vAt = vec3(p.x, top - vDepth, p.y);

  float cy = cos(uTurn.x), sy = sin(uTurn.x), cp = cos(uTurn.y), sp = sin(uTurn.y);
  mat3 turn = mat3(1, 0, 0, 0, cp, sp, 0, -sp, cp) * mat3(cy, 0, -sy, 0, 1, 0, sy, 0, cy);
  vec3 world = vec3(p.x, (vAt.y - 90.0) * SCALE + uGap * float(3 - layer), p.y + 0.5);
  vec3 seen = turn * world - vec3(0, 0, uDistance);
  vNormal = turn * normal;
  vView = seen;
  float near = 0.5, far = 20.0;
  gl_Position = vec4(seen.x * ${float(FOCAL)} / uAspect - uShift.x * seen.z, seen.y * ${float(FOCAL)} - uShift.y * seen.z,
                     (seen.z * (near + far) + 2.0 * near * far) / (near - far), -seen.z);
}`;

/** Colors follow a stained tissue section: violet cell bodies, pink fibers, brown pigment, red blood. */
export const FRAGMENT = `#version 300 es
precision highp float;
precision highp int;

uniform float uWet, uSwollen;
uniform sampler2D uPhoto;
flat in int vLayer;
flat in int vSide;
in vec3 vAt, vNormal, vView;
in float vDepth, vThick, vFluid, vDeposit, vGap;
out vec4 fragment;

vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }

vec3 hash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

float noise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec2 o = vec2(0, 1);
  return mix(mix(mix(hash(i).x, hash(i + o.yxx).x, f.x), mix(hash(i + o.xyx).x, hash(i + o.yyx).x, f.x), f.y),
             mix(mix(hash(i + o.xxy).x, hash(i + o.yxy).x, f.x), mix(hash(i + o.xyy).x, hash(i + o.yyy).x, f.x), f.y), f.z);
}

/** Distance to the nearest cell's middle, the second nearest, and a number that belongs to that cell. */
vec3 cell(vec3 p, float mess) {
  vec3 i = floor(p), f = fract(p);
  vec3 best = vec3(9, 9, 0);
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 o = vec3(x, y, z), h = hash(i + o);
    vec3 d = o + 0.5 + mess * (h - 0.5) - f;
    float far = dot(d, d);
    if (far < best.x) best = vec3(far, best.x, h.z);
    else if (far < best.y) best.y = far;
  }
  return vec3(sqrt(best.xy), best.z);
}

/** Round cell bodies, packed in rows, in the tissue between them. */
vec3 nuclei(vec3 tissue, vec3 body, vec3 p, float size) {
  vec3 c = cell(p, 0.7);
  float edge = max(fwidth(c.x), 0.02);
  vec3 col = mix(body * (0.72 + 0.6 * c.z), tissue, smoothstep(size - edge, size + edge, c.x));
  return col * (1.0 - 0.25 * smoothstep(size * 0.4, size, c.x) * step(c.x, size));
}

void main() {
  vec3 n = normalize(vNormal), eye = normalize(-vView);
  // The block is drawn taller than life, so stretch the texture back to keep cells round.
  vec3 p = vec3(vAt.x, vAt.y * 0.00133, vAt.z);
  bool cut = vSide != 0;
  float grain = noise(p * 260.0);
  float gloss = 0.35;

  vec3 pink = linear(vec3(0.90, 0.68, 0.66)), pale = linear(vec3(0.95, 0.83, 0.78));
  vec3 violet = linear(vec3(0.40, 0.27, 0.47)), blood = linear(vec3(0.66, 0.10, 0.09));
  vec3 water = linear(vec3(0.075, 0.16, 0.19));
  vec3 col;
  float clear = 0.0;

  if (vLayer == 0) {
    float strands = noise(vec3(p.x * 9.0, p.y * 420.0, p.z * 160.0));
    col = mix(pale, pink, 0.35 + 0.5 * strands);
    if (cut) col = mix(linear(vec3(1.0, 0.95, 0.9)), col, smoothstep(2.0, 5.0, vDepth));
    else {
      vec2 uv = vec2(0.5, 0.505) + vec2(p.x, -p.z) * 0.2143;
      col = linear(texture(uPhoto, uv).rgb);
      col = mix(vec3(dot(col, vec3(0.3, 0.6, 0.1))), col, 0.86);
      col = mix(col, linear(vec3(0.93, 0.74, 0.42)), (1.0 - uWet) * 0.62 * smoothstep(12.0, 70.0, vDeposit));
      float bleed = smoothstep(0.42, 0.7, noise(p * 9.0) + 0.22) * smoothstep(8.0, 50.0, vDeposit) * smoothstep(135.0, 60.0, vDeposit);
      col = mix(col, blood * 0.42, uWet * bleed);
      col = mix(col, linear(vec3(0.72, 0.55, 0.42)), uWet * 0.5 * smoothstep(60.0, 130.0, vDeposit));
      gloss = 1.0;
    }
  } else if (vLayer == 1) {
    vec3 fibers = mix(pink, pale, 0.65 * grain);
    float cells = cut ? smoothstep(0.55, 0.47, vDepth / max(vThick, 1.0)) : 1.0;
    col = mix(fibers, nuclei(fibers, violet * 1.25, p * 30.0, 0.36), cells);
  } else if (vLayer == 2) {
    col = nuclei(pink * 0.8, violet, p * 46.0, 0.42);
  } else if (vLayer == 3) {
    col = mix(pink, pale, noise(vec3(p.x * 200.0, p.y * 60.0, p.z * 200.0)));
  } else if (vLayer == 4) {
    float solid = max(vThick - vFluid, 1.0), at = vDepth / solid;
    if (cut) {
      vec3 bodies = nuclei(pink * 0.7, violet * 0.8, p * 52.0, 0.43);
      float rods = 0.5 + 0.5 * sin((p.x + p.z) * 620.0);
      vec3 tips = mix(linear(vec3(0.86, 0.70, 0.60)), linear(vec3(0.98, 0.92, 0.84)), rods);
      col = mix(bodies, tips, smoothstep(0.68, 0.70, at));
      col = mix(col, linear(vec3(0.55, 0.30, 0.36)), smoothstep(0.02, 0.0, abs(at - 0.69)));
      clear = smoothstep(0.0, 2.5, vDepth - solid) * step(1.0, vFluid);
    } else col = nuclei(pink * 0.7, violet * 0.8, p * 52.0, 0.43);
  } else if (vLayer == 5) {
    vec3 c = cell(p * vec3(44.0, 30.0, 44.0), 0.55);
    vec3 pigment = mix(linear(vec3(0.17, 0.10, 0.07)), linear(vec3(0.42, 0.26, 0.17)), smoothstep(0.02, 0.22, c.y - c.x) * (0.6 + 0.5 * c.z));
    col = pigment;
    if (cut) {
      float under = smoothstep(${float(LAYERS[5].thickness - 1.5)}, ${float(LAYERS[5].thickness + 1.5)}, vDepth);
      vec3 fat = linear(vec3(0.93, 0.75, 0.42)) * (0.75 + 0.45 * noise(p * 90.0));
      vec3 vessel = cell(p * vec3(22.0, 26.0, 22.0), 0.9);
      vec3 growth = mix(blood * 1.25, linear(vec3(0.80, 0.55, 0.45)), smoothstep(0.30, 0.34, vessel.x));
      growth = mix(growth, blood * 0.35, smoothstep(0.05, 0.0, abs(vessel.x - 0.32)));
      col = mix(pigment, mix(fat, growth, uWet), under);
    }
  } else {
    vec3 c = cell(p * vec3(15.0, 19.0, 15.0), 0.8);
    vec3 wall = linear(vec3(0.50, 0.24, 0.20)) * (0.75 + 0.5 * grain);
    float size = 0.30 + 0.16 * c.z;
    col = mix(blood * 1.2, wall, smoothstep(size, size + 0.05, c.x));
    col = mix(col, blood * 0.3, smoothstep(0.05, 0.0, abs(c.x - size - 0.02)));
  }

  // Pockets of fluid between the fibers.
  if (cut && vLayer >= 2 && vLayer <= 4) {
    float reach = exp(-dot(p.xz, p.xz) / 0.20);
    float amount = max(uSwollen * reach, 0.55 * uWet * reach * float(vLayer == 2));
    vec3 c = cell(p * vec3(7.0, 11.5, 7.0) + 4.0, 0.6);
    float inside = min(vDepth, vThick - vFluid - vDepth);
    clear = max(clear, smoothstep(0.0, 0.035, amount * 0.78 - c.x) * smoothstep(1.0, 7.0, inside));
  }
  col = mix(col, water * (0.75 + 0.5 * noise(p * 6.0)), clear);
  gloss = mix(gloss, 0.9, clear);

  vec3 lamp = normalize(vec3(-0.45, 0.72, 0.62)), fill = normalize(vec3(0.8, 0.15, 0.55));
  float key = max(0.0, (dot(n, lamp) + 0.25) / 1.25);
  vec3 light = vec3(1.0, 0.96, 0.90) * 1.65 * key + vec3(0.55, 0.70, 0.78) * 0.34 * max(0.0, dot(n, fill)) + 0.16;
  if (!cut && vLayer > 0) {
    // Pulled apart, each layer stands in the shade of the one above, brightest at the open edges.
    float edge = min(-vAt.z, 1.0 - abs(vAt.x));
    light *= mix(0.12, 1.0, vGap / (vGap + 0.9 * edge + 0.02));
  }
  if (cut) light *= 0.82 + 0.18 * smoothstep(0.0, 0.25, vDepth / max(vThick, 1.0));
  vec3 bumpy = normalize(n + 0.05 * (hash(floor(p * 420.0)) - 0.5) + 0.10 * (vec3(noise(p * 34.0), noise(p * 34.0 + 9.0), noise(p * 34.0 + 20.0)) - 0.5));
  float shine = pow(max(0.0, dot(bumpy, normalize(lamp + eye))), 70.0);
  col = col * light + gloss * shine * vec3(0.55, 0.52, 0.48);
  col += 0.05 * gloss * pow(1.0 - max(0.0, dot(n, eye)), 4.0);
  col = col / (1.0 + 0.32 * col);
  fragment = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}`;
