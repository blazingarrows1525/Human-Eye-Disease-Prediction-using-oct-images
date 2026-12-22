/** World size of the OCT slice: half its width, and its height at the real scan's 1536 x 380 proportions. */
export const SLICE_HALF_WIDTH = 0.64;
export const SLICE_HEIGHT = (2 * SLICE_HALF_WIDTH * 380) / 1536;
export const FOCAL = 2.2;

/**
 * Two ray-traced scenes in one pass. Pixels are measured from the centre of the view in half-heights, y up.
 *
 * Eye: units of one iris radius (5.9 mm), so the cornea keeps its real curve (7.8 mm) and depth (3 mm).
 * The ray bends at the cornea before it reaches the iris photograph, which is what makes the iris look sunken.
 *
 * Retina: a fundus photograph on a shallow bowl, with a real OCT slice standing on the macula.
 */
export const FRAGMENT = `#version 300 es
precision highp float;

uniform vec2 uRes, uLight, uCentre, uGaze;
uniform float uTime, uFocus, uEyeOn, uZoom, uPupil;
uniform float uRetinaOn, uElevation, uDistance, uLookY, uAmbient, uSpot, uSweep, uSweepOn, uRise, uFloor;
uniform sampler2D uIris, uFundus, uSlice;
out vec4 fragment;

const float CORNEA = 1.32, CHAMBER = 0.51, SCLERA = 2.03, BOWL = 2.4;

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

vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }

/** Stretch the iris between the moving pupil edge and the fixed outer edge, as the real muscle does. */
vec2 irisUv(vec2 p) {
  float r = max(length(p), 1e-4);
  float v = clamp((r - uPupil) / (1.0 - uPupil), 0.0, 1.0);
  return 0.5 + 0.5 * p / r * (0.40 + 0.60 * v);
}

float fibre(vec2 p, float lod) { return dot(textureLod(uIris, irisUv(p), lod).rgb, vec3(0.333)); }

/** A tall window, off to the upper left, as the cornea would mirror it. */
float windowLight(vec3 d) {
  if (d.z < 0.02) return 0.0;
  vec2 w = mat2(0.985, -0.17, 0.17, 0.985) * (d.xy / d.z - vec2(-1.05, 1.10));
  vec2 edge = abs(w) - vec2(0.50, 0.70);
  float pane = smoothstep(0.05, -0.03, max(edge.x, edge.y));
  float bars = smoothstep(0.015, 0.05, abs(w.x)) * smoothstep(0.015, 0.05, abs(w.y + 0.08));
  return pane * bars * (0.75 + 0.35 * w.y);
}

vec3 eye(vec2 px) {
  float cx = cos(uGaze.x), sx = sin(uGaze.x), cy = cos(uGaze.y), sy = sin(uGaze.y);
  mat3 turn = mat3(cx, 0, -sx, 0, 1, 0, sx, 0, cx) * mat3(1, 0, 0, 0, cy, sy, 0, -sy, cy);
  vec3 camera = vec3(0, 0, 5);
  vec3 ro = camera * turn;
  vec3 rd = normalize(vec3((px - uCentre) / uZoom, 0) - camera) * turn;
  vec3 lamp = vec3((uLight - uCentre) / uZoom, 1.5) * turn;
  float lod = max(0.0, log2(float(textureSize(uIris, 0).x) / (uZoom * uRes.y)) - 0.35);
  float blur = (1.0 - uFocus) * 5.5;

  vec3 centre = vec3(0, 0, CHAMBER - CORNEA);
  vec3 oc = ro - centre;
  float b = dot(oc, rd), h = b * b - dot(oc, oc) + CORNEA * CORNEA;
  vec3 pos = ro + rd * (-b - sqrt(max(h, 0.0)));

  if (h > 0.0 && pos.z > 0.0) {
    vec3 n = (pos - centre) / CORNEA;
    vec3 bent = refract(rd, n, 1.0 / 1.336);
    vec3 hit = pos - bent * (pos.z / bent.z);
    hit += bent / bent.z * 0.07 * fibre(hit.xy, lod + 1.5 + blur);
    float r = length(hit.xy);

    const float e = 0.007;
    vec2 slope = vec2(fibre(hit.xy + vec2(e, 0), lod + 0.5 + blur) - fibre(hit.xy - vec2(e, 0), lod + 0.5 + blur),
                      fibre(hit.xy + vec2(0, e), lod + 0.5 + blur) - fibre(hit.xy - vec2(0, e), lod + 0.5 + blur));
    vec3 bumps = normalize(vec3(-slope * 2.4, 1.0));
    vec3 toLamp = lamp - vec3(hit.xy, 0);
    float d2 = dot(toLamp, toLamp);
    float lit = max(dot(bumps, toLamp / sqrt(d2)), 0.0) * 3.4 / (1.0 + d2);
    vec2 away = -lamp.xy / max(length(lamp.xy), 0.3);
    float focusLight = pow(max(dot(hit.xy / max(r, 1e-3), away), 0.0), 2.0)
      * smoothstep(0.45, 0.92, r) * smoothstep(0.1, 1.1, length(lamp.xy));

    vec3 iris = linear(textureLod(uIris, irisUv(hit.xy), lod + blur).rgb);
    vec3 col = iris * (0.34 + 1.35 * lit + 1.1 * focusLight);
    col *= mix(vec3(1), vec3(0.03, 0.05, 0.06), smoothstep(0.78, 1.0, r));
    col *= smoothstep(uPupil - 0.004, uPupil + 0.055 + 0.03 * blur, r);

    vec3 wet = normalize(n + 0.004 * (vec3(noise(pos.xy * 9.0 + uTime * 0.15), noise(pos.yx * 11.0 - uTime * 0.12), 0.5) - 0.5));
    vec3 mirrored = turn * reflect(rd, wet);
    float fresnel = 0.025 + 0.975 * pow(1.0 - max(dot(-rd, wet), 0.0), 5.0);
    float glint = max(dot(mirrored, normalize(vec3((uLight - uCentre) / uZoom, 1.5) - turn * pos)), 0.0);
    col += vec3(0.80, 0.92, 1.0) * windowLight(mirrored) * fresnel * 17.0 * uFocus;
    col += vec3(1.0, 0.97, 0.90) * (1.6 * smoothstep(0.9968, 0.9986, glint) + 0.05 * pow(glint, 70.0)) * uFocus;
    return col;
  }

  vec3 ball = vec3(0, 0, -sqrt(SCLERA * SCLERA - 1.0));
  oc = ro - ball;
  b = dot(oc, rd);
  h = b * b - dot(oc, oc) + SCLERA * SCLERA;
  if (h < 0.0) return vec3(0);
  pos = ro + rd * (-b - sqrt(h));
  vec3 n = (pos - ball) / SCLERA;
  float r = length(pos.xy);
  vec3 toLamp = lamp - pos;
  float d2 = dot(toLamp, toLamp);
  float lit = max(dot(n, toLamp / sqrt(d2)), 0.0) * 3.0 / (1.0 + 1.6 * d2);
  vec2 q = pos.xy * 2.3 + 0.55 * vec2(noise(pos.xy * 3.1), noise(pos.yx * 3.7 + 9.0));
  float vein = pow(1.0 - abs(2.0 * noise(q * 1.7) - 1.0), 14.0) + 0.6 * pow(1.0 - abs(2.0 * noise(q * 3.9 + 4.0) - 1.0), 18.0);
  vec3 white = mix(vec3(0.50, 0.43, 0.38), vec3(0.42, 0.08, 0.05), clamp(vein, 0.0, 1.0) * smoothstep(1.05, 1.45, r) * 0.8);
  return white * lit * smoothstep(0.99, 1.22, r) * smoothstep(1.85, 1.12, r) * 0.62;
}

float bowl(vec3 ro, vec3 rd) {
  vec3 oc = ro - vec3(0, BOWL, 0);
  float b = dot(oc, rd);
  return -b + sqrt(max(b * b - dot(oc, oc) + BOWL * BOWL, 0.0));
}

vec3 retina(vec2 px) {
  float c = cos(uElevation), s = sin(uElevation);
  vec3 back = vec3(0, s, c), up = vec3(0, c, -s);
  vec3 ro = vec3(0, uLookY, 0) + back * uDistance;
  vec3 rd = normalize(vec3(px.x, 0, 0) + up * px.y - back * ${FOCAL.toFixed(1)});
  vec3 lampRay = normalize(vec3(uLight.x, 0, 0) + up * uLight.y - back * ${FOCAL.toFixed(1)});
  vec3 lamp = ro + lampRay * bowl(ro, lampRay);

  float t = bowl(ro, rd);
  vec3 hit = ro + rd * t;
  float r = length(hit.xz);
  vec3 col = vec3(0);
  if (r < 1.0) {
    vec2 uv = 0.5 + 0.4925 * vec2(hit.x, -hit.z);
    float lod = max(0.0, log2(1411.0 * t / (${FOCAL.toFixed(1)} * uRes.y)) - 0.3);
    vec2 d = hit.xz - lamp.xz;
    float spot = 0.62 * exp(-dot(d, d) * 6.0) + 0.38 * smoothstep(0.46, 0.30, length(d));
    vec3 n = normalize(vec3(0, BOWL, 0) - hit);
    float sheen = pow(max(dot(reflect(rd, n), normalize(vec3(lamp.x, 1.1, lamp.z) - hit)), 0.0), 34.0);
    col = linear(textureLod(uFundus, uv, lod).rgb) * (uAmbient + 1.45 * uSpot * spot);
    col += vec3(1.0, 0.86, 0.72) * sheen * 0.05 * uSpot;
    float beam = abs(hit.z - uSweep);
    float reach = smoothstep(${SLICE_HALF_WIDTH.toFixed(2)}, ${(SLICE_HALF_WIDTH - 0.05).toFixed(2)}, abs(hit.x));
    col += vec3(0.78, 1.0, 0.90) * uSweepOn * reach * (1.3 * smoothstep(0.006, 0.001, beam) + 0.20 * exp(-beam * 26.0));
    col *= smoothstep(1.0, 0.95, r) * uFloor;
  }

  if (uRise > 0.0 && rd.z < -1e-4) {
    float ts = -ro.z / rd.z;
    vec3 p = ro + rd * ts;
    float v = p.y / ${SLICE_HEIGHT.toFixed(4)} + 1.0 - uRise;
    float across = abs(p.x) / ${SLICE_HALF_WIDTH.toFixed(2)};
    if (p.y > 0.0 && v < 1.0 && across < 1.0) {
      float hidden = ts > t && r < 1.0 ? uFloor : 0.0;
      vec2 uv = vec2(0.5 + 0.5 * p.x / ${SLICE_HALF_WIDTH.toFixed(2)}, v);
      float lod = max(0.0, log2(1536.0 * ts / (1.28 * ${FOCAL.toFixed(1)} * 0.5 * uRes.y)) - 0.3);
      float grey = textureLod(uSlice, uv, lod).r;
      float alpha = mix(1.0, smoothstep(0.06, 0.34, grey), uFloor) * smoothstep(1.0, 0.94, across)
        * smoothstep(0.0, 0.10, v) * smoothstep(1.0, 0.90, v) * (1.0 - hidden);
      col = mix(col, vec3(pow(grey, 2.2)) * mix(1.0, 1.7, uFloor), alpha);
    }
  }
  return col;
}

void main() {
  vec2 px = (2.0 * gl_FragCoord.xy - uRes) / uRes.y;
  vec3 col = vec3(0);
  if (uEyeOn > 0.0) {
    vec3 c = eye(px) * uEyeOn;
    col += c / (1.0 + 0.22 * c);
  }
  if (uRetinaOn > 0.0) col += retina(px) * uRetinaOn;
  col = pow(max(col, 0.0), vec3(1.0 / 2.2));
  col += (hash(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) * 0.018;
  fragment = vec4(col, 1);
}`;
