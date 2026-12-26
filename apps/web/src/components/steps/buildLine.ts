import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { makeStudio } from "@/components/three/studio";
import data from "@/data/scans.json";
import { MIN_CONFIDENCE } from "@/lib/results";

/**
 * One scan on its way through the model, from left to right through a dark room. The place on the way is a number: 0 at
 * the upload, 1 where it's resized, and so on. One unit is the height of the picture that the model reads.
 */

const { steps } = data;
const [uploadWidth, uploadHeight] = steps.upload;
const [inputWidth, inputHeight] = steps.size;
const [left, top, right, bottom] = steps.box;
export const SHARES = Object.entries(steps.probabilities).sort((a, b) => b[1] - a[1]);

const fitted = Math.min(inputWidth / ((right - left) * uploadWidth), inputHeight / ((bottom - top) * uploadHeight)) / inputHeight;
const UPLOAD = [uploadWidth * fitted, uploadHeight * fitted];
const CUT = [(right - left) * UPLOAD[0], (bottom - top) * UPLOAD[1]];
const PAGE = [inputWidth / inputHeight, 1];
const EYE_LEVEL = 1.02;
const TALL = 2.2;

const STACKS = (() => {
  const widths = [1.7, 1.35, 1.05, 0.8];
  const gap = 0.42;
  let x = 14 - (widths.reduce((sum, width) => sum + width) + 3 * gap) / 2;
  return widths.map((width) => {
    const middle = x + width / 2;
    x += width + gap;
    return { x: middle, width };
  });
})();

/** Where the camera looks at each step, from which side, and how much has to fit in the picture. */
const VIEWS = [
  { x: 0, y: 1, around: -0.42, above: 0.1, width: 2.5, height: 1.95 },
  { x: 4, y: 0.95, around: 0.3, above: 0.08, width: 2.6, height: 1.75 },
  { x: 8, y: 0.95, around: 0, above: 0.12, width: 4.6, height: 1.75 },
  { x: 14.1, y: 1.05, around: -0.3, above: 0.2, width: 6, height: 2.3 },
  { x: 20, y: 1.25, around: 0.32, above: 0.14, width: 4.5, height: 2.9 },
  { x: 20, y: 1.35, around: -0.26, above: 0.2, width: 4.8, height: 2.9 },
  { x: 26.5, y: 1, around: 0.2, above: 0.05, width: 2.4, height: 1.95 },
];

const COLUMN_X = SHARES.map((_, i) => 20 + (i - 1.5) * 1.02);
const columnTop = (share: number) => Math.max(0.012, TALL * share);

/** The words in the scene: where each belongs, whether it stands above that place, and at which steps it shows. */
export const PLACES: Record<string, { at: [number, number, number]; steps: number[]; above?: boolean }> = {
  size: { at: [4, 0.36, 0], steps: [1] },
  plain: { at: [6.98, 0.36, 0.2], steps: [2] },
  mirrored: { at: [9.02, 0.36, 0.2], steps: [2] },
  ...Object.fromEntries(STACKS.map(({ x, width }, i) => [`stage-${i}`, { at: [x, EYE_LEVEL - width / 4 - 0.14, 0], steps: [3] }])),
  ...Object.fromEntries(SHARES.map(([code, share], i) => [code, { at: [COLUMN_X[i], columnTop(share) + 0.24, 0], steps: [4, 5], above: true }])),
  limit: { at: [22.35, TALL * MIN_CONFIDENCE, 0.7], steps: [5] },
};

const clamp = (value: number) => Math.min(1, Math.max(0, value));
const smooth = (value: number) => clamp(value) ** 2 * (3 - 2 * clamp(value));
const mix = (from: number, to: number, share: number) => from + (to - from) * share;

export type Line = ReturnType<typeof buildLine>;

export function buildLine(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, pictures: Record<"whole" | "heat" | "input" | "maps", HTMLImageElement>) {
  const studio = makeStudio(canvas, gl, { fov: 30, light: [6, 9, 7], spread: 5 });
  const { scene, camera, renderer, sun } = studio;
  renderer.setClearColor("#000", 1);
  scene.environmentIntensity = 0.45;
  const fog = (scene.fog = new THREE.Fog("#000", 8, 20));

  const texture = (picture: HTMLImageElement) => {
    const made = new THREE.Texture(picture);
    made.colorSpace = THREE.SRGBColorSpace;
    made.anisotropy = 8;
    made.needsUpdate = true;
    return made;
  };
  const maps = { whole: texture(pictures.whole), heat: texture(pictures.heat), input: texture(pictures.input), maps: texture(pictures.maps) };
  // The model's maps are only a few pixels wide, and that is worth seeing.
  maps.maps.magFilter = THREE.NearestFilter;
  maps.maps.generateMipmaps = false;
  maps.maps.minFilter = THREE.LinearFilter;

  /** A picture that glows like a screen, in its own true colors. `part` is the piece of it to show, from the top left. */
  function screen(map: THREE.Texture, width: number, height: number, part = [0, 0, 1, 1]) {
    const geometry = new THREE.PlaneGeometry(width, height);
    const [x0, y0, x1, y1] = part;
    const uv = geometry.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, mix(x0, x1, uv.getX(i)), 1 - mix(y1, y0, uv.getY(i)));
    return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map, toneMapped: false, transparent: true }));
  }
  const rimMaterial = new THREE.MeshStandardMaterial({ color: "#aebbc0", metalness: 1, roughness: 0.35, envMapIntensity: 1.6 });
  /** Four thin bars around a picture. */
  function frame(width: number, height: number, thick = 0.02, material: THREE.Material = rimMaterial) {
    const group = new THREE.Group();
    for (const side of [-1, 1]) {
      const upright = new THREE.Mesh(new THREE.BoxGeometry(thick, height + 2 * thick, thick), material);
      upright.position.x = (side * (width + thick)) / 2;
      const level = new THREE.Mesh(new THREE.BoxGeometry(width, thick, thick), material);
      level.position.y = (side * (height + thick)) / 2;
      group.add(upright, level);
    }
    return group;
  }

  const world = new THREE.Group();
  scene.add(world);

  // 0. The upload, and the part of it that holds the scan.
  const upload = new THREE.Group();
  const middle = [((left + right) / 2 - 0.5) * UPLOAD[0], (0.5 - (top + bottom) / 2) * UPLOAD[1]];
  const whole = screen(maps.whole, UPLOAD[0], UPLOAD[1]);
  const hole = new THREE.Mesh(new THREE.PlaneGeometry(CUT[0], CUT[1]), new THREE.MeshBasicMaterial({ color: "#000" }));
  hole.position.set(middle[0], middle[1], 0.003);
  const beam = new THREE.MeshBasicMaterial({ color: "#ffffff", toneMapped: false, fog: false });
  const edge = frame(CUT[0], CUT[1], 0.012, beam);
  edge.position.set(middle[0], middle[1], 0.01);
  upload.add(whole, hole, edge, frame(UPLOAD[0], UPLOAD[1]));
  upload.position.y = EYE_LEVEL;
  const cut = new THREE.Group();
  cut.add(screen(maps.whole, CUT[0], CUT[1], [left, top, right, bottom]));

  // 1. The frame that the model reads, black where the scan doesn't fill it. 2. The same page, turned over.
  const page = new THREE.Group();
  const backing = new THREE.Mesh(new THREE.PlaneGeometry(PAGE[0], PAGE[1]), new THREE.MeshBasicMaterial({ color: "#05080a" }));
  backing.position.z = -0.004;
  const read = screen(maps.input, PAGE[0], PAGE[1]);
  page.add(backing, read, frame(PAGE[0], PAGE[1]));
  const twin = new THREE.Group();
  const leaf = screen(maps.input, PAGE[0], PAGE[1], [1, 0, 0, 1]);
  leaf.material.side = THREE.DoubleSide;
  const turned = new THREE.Group();
  turned.add(leaf, frame(PAGE[0], PAGE[1]));
  turned.position.x = PAGE[0] / 2 + 0.03;
  twin.add(turned);

  // 3. What the network makes of the page, in four stages.
  let row = 0;
  const sheets = steps.stages.flatMap(({ shown, width, height }, stage) => {
    const from = row;
    row += height;
    const { width: wide } = STACKS[stage];
    const [sheetWidth, sheetHeight] = [pictures.maps.naturalWidth, pictures.maps.naturalHeight];
    return Array.from({ length: shown }, (_, i) => {
      const group = new THREE.Group();
      const part = [(i * width) / sheetWidth, from / sheetHeight, ((i + 1) * width) / sheetWidth, (from + height) / sheetHeight];
      group.add(screen(maps.maps, wide, wide / 2, part), frame(wide, wide / 2, 0.008));
      const home = new THREE.Vector3(STACKS[stage].x + 0.05 * i, EYE_LEVEL + 0.085 * i, -0.3 * i);
      return { group, home, wide, wait: 0.1 * stage + 0.035 * i };
    });
  });

  // 4. One column for each answer. 5. The sheet of glass it has to break through.
  const chalk = new THREE.MeshStandardMaterial({ color: "#f3f6f6", roughness: 0.55 });
  const columns = SHARES.map(([, share], i) => {
    const column = new THREE.Mesh(new RoundedBoxGeometry(0.6, 1, 0.6, 3, 0.012), chalk);
    column.castShadow = column.receiveShadow = true;
    column.position.x = COLUMN_X[i];
    const plate = new THREE.Mesh(new RoundedBoxGeometry(0.82, 0.03, 0.82, 2, 0.012), rimMaterial);
    plate.position.set(COLUMN_X[i], 0.015, 0);
    plate.receiveShadow = true;
    world.add(plate);
    return { column, tall: columnTop(share) };
  });
  const amber = new THREE.MeshBasicMaterial({ color: "#ffaa00", toneMapped: false });
  const limit = new THREE.Group();
  const pane = new THREE.Mesh(
    new THREE.BoxGeometry(4.6, 0.02, 1.4),
    new THREE.MeshPhysicalMaterial({ color: "#c98500", emissive: "#ffaa00", emissiveIntensity: 0.1, roughness: 0.04, envMapIntensity: 1.6, transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending, depthWrite: false }),
  );
  const rim = frame(4.6, 1.4, 0.014, amber);
  rim.rotation.x = Math.PI / 2;
  limit.add(pane, rim);
  limit.position.x = 20;

  // 6. The upload again, with the model's attention on it.
  const answer = new THREE.Group();
  const heat = screen(maps.heat, UPLOAD[0], UPLOAD[1]);
  answer.add(screen(maps.whole, UPLOAD[0], UPLOAD[1]), heat, frame(UPLOAD[0], UPLOAD[1]));
  answer.position.set(26.5, EYE_LEVEL, 0);

  // A rail on the floor shows how far along the way the scan is.
  const rail = new THREE.Mesh(new THREE.BoxGeometry(1, 0.012, 0.03), new THREE.MeshStandardMaterial({ color: "#33454b", roughness: 0.6 }));
  const lit = new THREE.Mesh(new THREE.BoxGeometry(1, 0.014, 0.034), new THREE.MeshBasicMaterial({ color: "#ffffff", toneMapped: false }));
  const RAIL = [-1, 27.5];
  rail.scale.x = RAIL[1] - RAIL[0];
  rail.position.set((RAIL[0] + RAIL[1]) / 2, 0.006, 0.95);

  world.add(upload, cut, page, twin, ...sheets.map(({ group }) => group), ...columns.map(({ column }) => column), limit, answer, rail, lit);

  // A black floor, polished: the room is drawn a second time upside down below it, and shimmers through.
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(90, 40), new THREE.MeshStandardMaterial({ color: "#070b0d", roughness: 0.55, transparent: true, opacity: 0.88 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.x = 13;
  floor.receiveShadow = true;
  scene.add(floor);
  renderer.autoClear = false;

  const aim = new THREE.Vector3();
  const flat = new THREE.Vector3();
  let look = VIEWS[0];

  function place(at: number) {
    const leave = smooth(at);
    cut.position.set(mix(middle[0], 4, leave), EYE_LEVEL + mix(middle[1], 0, leave) + 0.28 * Math.sin(Math.PI * leave), mix(0.34, 0.02, leave) + 0.9 * Math.sin(Math.PI * leave));
    cut.rotation.y = -0.5 * Math.sin(Math.PI * leave);
    cut.visible = at < 1;

    const open = smooth(at - 1);
    page.position.set(mix(4, 8 - PAGE[0] / 2 - 0.03, open), EYE_LEVEL, 0);
    page.rotation.y = 0;
    read.visible = at >= 1;
    twin.position.set(mix(4 + PAGE[0] / 2 + 0.03, 8, open), EYE_LEVEL, 0.03);
    twin.rotation.y = -Math.PI * (1 - smooth(1.5 * (at - 1) - 0.45));
    twin.visible = at > 1;

    for (const { group, home, wide, wait } of sheets) {
      const go = smooth((at - 2 - wait) / 0.5);
      group.visible = go > 0;
      group.position.set(mix(8, home.x, go), mix(EYE_LEVEL, home.y, go), mix(0.1, home.z, go) + 1.1 * Math.sin(Math.PI * go));
      group.rotation.y = 0.8 * Math.sin(Math.PI * go);
      group.scale.setScalar(mix(0.4 / wide, 1, go));
    }

    const rise = smooth(1.4 * (at - 3) - 0.35);
    for (const { column, tall } of columns) {
      column.scale.y = Math.max(0.001, tall * rise);
      column.position.y = 0.03 + (tall * rise) / 2;
    }
    limit.visible = at > 4;
    limit.position.y = mix(3.6, 0.03 + TALL * MIN_CONFIDENCE, smooth(1.25 * (at - 4)));

    const land = smooth(1.4 * (at - 5) - 0.4);
    heat.position.z = mix(1.3, 0.006, land);
    heat.material.opacity = land;

    const reached = mix(RAIL[0], RAIL[1], clamp((mix(...ends(at)) - RAIL[0] + 0.2) / (RAIL[1] - RAIL[0])));
    lit.scale.x = reached - RAIL[0];
    lit.position.set((RAIL[0] + reached) / 2, 0.007, 0.95);
  }

  function ends(at: number): [number, number, number] {
    const from = Math.min(VIEWS.length - 2, Math.floor(at));
    return [VIEWS[from].x, VIEWS[from + 1].x, smooth(at - from)];
  }

  return {
    /** `wide` is the share of the picture's width, from its left, that has nothing in front of it. */
    draw(at: number, aspect: number, wide: number, sway: { x: number; y: number }) {
      place(at);
      const from = Math.min(VIEWS.length - 2, Math.floor(at));
      const share = smooth(at - from);
      const [a, b] = [VIEWS[from], VIEWS[from + 1]];
      look = Object.fromEntries(Object.keys(a).map((key) => [key, mix(a[key as keyof typeof a], b[key as keyof typeof a], share)])) as typeof a;

      const tall = 2 * Math.tan((camera.fov * Math.PI) / 360);
      const far = Math.max(look.width / (tall * aspect * wide * 0.9), look.height / (tall * 0.84)) + 0.4;
      const [around, above] = [look.around + 0.1 * sway.x, look.above + 0.05 * sway.y];
      aim.set(look.x, look.y, 0);
      camera.position.set(Math.sin(around) * Math.cos(above), Math.sin(above), Math.cos(around) * Math.cos(above)).multiplyScalar(far).add(aim);
      camera.lookAt(aim);
      camera.setViewOffset(1, 1, (1 - wide) / 2, 0, 1, 1);
      fog.near = far + 1.5;
      fog.far = far + 9;
      sun.position.set(look.x + 5, 9, 7);
      sun.target.position.set(look.x, 0, 0);
      studio.fit(aspect);

      renderer.clear();
      floor.visible = false;
      world.scale.y = -1;
      renderer.render(scene, camera);
      renderer.clearDepth();
      floor.visible = true;
      world.scale.y = 1;
      renderer.render(scene, camera);
    },
    /** Where a point of the room is in the picture, both from 0 to 1, counted from the top left. */
    project([x, y, z]: [number, number, number]) {
      flat.set(x, y, z).project(camera);
      return { x: (flat.x + 1) / 2, y: (1 - flat.y) / 2 };
    },
    dispose: () => studio.dispose(),
  };
}
