import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { ease, makeStudio, shadowFloor } from "@/components/three/studio";
import { QUESTIONS, TESTS } from "../tests";
import { engrave, paint } from "./pictures";

/** An optician's case of trial lenses, opened toward the viewer. One lens is one unit wide. */

const [ACROSS, DEEP, STEP, FLOOR] = [1.2, 0.98, 0.6, 0.22];
const LEAN = -0.5;
const RIMS = ["#a8201a", "#38625f"];

export function buildCase(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, iris: HTMLImageElement) {
  const studio = makeStudio(canvas, gl, { fov: 26, light: [-4.5, 9, 6.5], spread: 7 });
  const { scene, camera } = studio;
  scene.add(shadowFloor(60, 0.28));
  // Turned so that the room's lamps are mirrored at the edge of the lenses and not in front of the pictures.
  scene.environmentRotation.set(-0.7, 0.5, 0);

  const metal = new THREE.MeshStandardMaterial({ color: "#e6ecee", metalness: 1, roughness: 0.3, envMapIntensity: 2.2 });
  const velvet = new THREE.MeshPhysicalMaterial({ color: "#0c2426", roughness: 1, sheen: 0.7, sheenColor: new THREE.Color("#3f7a73"), sheenRoughness: 0.4, envMapIntensity: 0.2 });
  const steel = new THREE.MeshStandardMaterial({ color: "#eef1f2", metalness: 0.9, roughness: 0.22 });
  // Clear glass takes nothing away. It only adds what it mirrors, so the material is black and laid on top as light.
  const glass = new THREE.MeshPhysicalMaterial({ color: "#000", roughness: 0.03, ior: 2, clearcoat: 1, clearcoatRoughness: 0, envMapIntensity: 1.2, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
  const rims = RIMS.map((color) => new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.32, envMapIntensity: 1.4 }));

  const shapes = {
    rim: new THREE.TorusGeometry(0.475, 0.042, 20, 96),
    card: new THREE.CircleGeometry(0.455, 96),
    // A cap cut from a large ball: thickest in the middle, like a magnifying glass.
    dome: new THREE.SphereGeometry(0.95, 64, 24, 0, 2 * Math.PI, 0, Math.asin(0.455 / 0.95)),
    back: new THREE.CylinderGeometry(0.475, 0.475, 0.05, 64),
    tab: new RoundedBoxGeometry(0.36, 0.2, 0.05, 3, 0.02),
    label: new THREE.PlaneGeometry(0.32, 0.16),
    slot: new RoundedBoxGeometry(1.0, 0.1, 0.13, 2, 0.03),
  };

  interface Lens {
    group: THREE.Group;
    home: THREE.Vector3;
    lifted: number;
  }
  const lenses: Lens[] = TESTS.map((test) => {
    const group = new THREE.Group();
    const row = QUESTIONS.findIndex(({ tests }) => tests.includes(test));
    const picture = new THREE.CanvasTexture(paint(test.name, iris));
    picture.colorSpace = THREE.SRGBColorSpace;
    picture.anisotropy = 8;
    const card = new THREE.Mesh(shapes.card, new THREE.MeshStandardMaterial({ map: picture, color: "#d6d6d6", roughness: 1, envMapIntensity: 0.7 }));
    const dome = new THREE.Mesh(shapes.dome, glass);
    dome.rotation.x = Math.PI / 2;
    dome.position.z = 0.035 - 0.95 * Math.cos(Math.asin(0.455 / 0.95));
    const rim = new THREE.Mesh(shapes.rim, rims[row]);
    const back = new THREE.Mesh(shapes.back, steel);
    back.rotation.x = Math.PI / 2;
    back.position.z = -0.03;
    const handle = new THREE.Group();
    const tab = new THREE.Mesh(shapes.tab, steel);
    const words = new THREE.CanvasTexture(engrave(`${test.minutes} min`));
    words.colorSpace = THREE.SRGBColorSpace;
    words.anisotropy = 8;
    const label = new THREE.Mesh(shapes.label, new THREE.MeshStandardMaterial({ map: words, color: "#dfe4e6", roughness: 0.7, envMapIntensity: 0.7 }));
    label.position.z = 0.0262;
    handle.add(tab, label);
    handle.position.set(0, 0.6, 0);
    const turned = new THREE.Group();
    turned.rotation.z = -0.62;
    turned.add(handle);
    group.add(card, dome, rim, back, turned);
    group.traverse((part) => {
      part.castShadow = part !== dome && part !== label && part !== card;
      part.receiveShadow = part === card;
    });
    scene.add(group);
    return { group, home: new THREE.Vector3(), lifted: 0 };
  });
  lenses.forEach(({ group }, index) => group.traverse((part) => (part.userData.index = index)));

  const box = new THREE.Group();
  scene.add(box);
  let columns = 0;
  let size = { width: 0, depth: 0, height: 0 };

  /** Five lenses in a row on wide screens, three on narrow ones. */
  function arrange(next: number) {
    if (next === columns) return;
    columns = next;
    box.traverse((part) => part instanceof THREE.Mesh && part.geometry !== shapes.slot && part.geometry.dispose());
    box.clear();
    const rows = Math.ceil(TESTS.length / columns);
    const width = columns * ACROSS + 0.35;
    const depth = rows * DEEP + 0.3;
    size = { width, depth, height: FLOOR + (rows - 1) * STEP };
    const add = (geometry: THREE.BufferGeometry, material: THREE.Material, x: number, y: number, z: number) => {
      const part = new THREE.Mesh(geometry, material);
      part.position.set(x, y, z);
      part.castShadow = part.receiveShadow = true;
      box.add(part);
      return part;
    };

    for (let row = 0; row < rows; row++) {
      const top = FLOOR + (rows - 1 - row) * STEP;
      const z = -depth / 2 + 0.15 + (row + 0.5) * DEEP;
      add(new THREE.BoxGeometry(width, top, DEEP), velvet, 0, top / 2, z);
      for (let column = 0; column < columns; column++) {
        const x = (column - (columns - 1) / 2) * ACROSS;
        add(shapes.slot, velvet, x, top + 0.03, z + 0.2);
        lenses[row * columns + column]?.home.set(x, top + 0.44, z + 0.02);
      }
    }
    // The shell follows the stairs at the sides and stands open at the front.
    const wall = 0.09;
    const side = new THREE.Shape();
    side.moveTo(depth / 2 + wall, 0);
    side.lineTo(depth / 2 + wall, FLOOR + 0.1);
    side.lineTo(-depth / 2 - wall, size.height + 0.3);
    side.lineTo(-depth / 2 - wall, 0);
    side.closePath();
    for (const end of [-1, 1]) {
      const plate = add(new THREE.ExtrudeGeometry(side, { depth: wall, bevelEnabled: true, bevelSize: 0.02, bevelThickness: 0.02, bevelSegments: 3 }), metal, end * (width / 2) + (end > 0 ? 0 : -wall), 0, 0);
      plate.rotation.y = -Math.PI / 2;
      plate.position.x = end > 0 ? width / 2 + wall : -width / 2;
    }
    add(new RoundedBoxGeometry(width + 2 * wall, FLOOR + 0.1, wall, 3, 0.03), metal, 0, (FLOOR + 0.1) / 2, depth / 2 + wall / 2);
    add(new RoundedBoxGeometry(width + 2 * wall, size.height + 0.3, wall, 3, 0.03), metal, 0, (size.height + 0.3) / 2, -depth / 2 - wall / 2);
  }

  const pointer = new THREE.Vector2();
  const turn = { x: 0, y: 0 };
  const ray = new THREE.Raycaster();
  const aim = new THREE.Vector3();

  return {
    /** Which lens is under this point, both from -1 to 1. */
    at(x: number, y: number): number | null {
      ray.setFromCamera(pointer.set(x, y), camera);
      const hit = ray.intersectObjects(scene.children, true).find(({ object }) => object.userData.index !== undefined);
      return hit ? hit.object.userData.index : null;
    },
    draw(dt: number, aspect: number, active: number | null, look: { x: number; y: number }, isNew: (...numbers: number[]) => boolean) {
      arrange(aspect > 1.15 ? 5 : 3);
      turn.x = ease(turn.x, 0.16 * look.x, dt, 5);
      turn.y = ease(turn.y, 0.07 * look.y, dt, 5);

      // Step back until the whole case fits, from a little above.
      const height = 2 * Math.tan((camera.fov * Math.PI) / 360);
      const far = Math.max((size.width + 0.55) / (height * aspect), (0.62 * size.depth + size.height + 1.35) / height) + size.depth / 2;
      const [around, above] = [turn.x, 0.62 + turn.y];
      aim.set(0, 0.42 * size.height + 0.36, 0.1);
      camera.position.set(Math.sin(around) * Math.cos(above), Math.sin(above), Math.cos(around) * Math.cos(above)).multiplyScalar(far).add(aim);
      camera.lookAt(aim);

      lenses.forEach((lens, i) => {
        lens.lifted = ease(lens.lifted, i === active ? 1 : 0, dt, 8);
        const up = lens.lifted;
        lens.group.position.copy(lens.home);
        lens.group.position.y += 0.62 * up;
        lens.group.position.z += 0.5 * up;
        // Whoever holds a lens up turns it toward their eye.
        lens.group.rotation.set(LEAN - 0.1 * up, around * up, 0);
        lens.group.scale.setScalar(1 + 0.32 * up);
      });
      if (!isNew(columns, turn.x, turn.y, ...lenses.map(({ lifted }) => lifted))) return;
      studio.fit(aspect);
      studio.renderer.render(scene, camera);
    },
    dispose() {
      glass.dispose();
      Object.values(shapes).forEach((shape) => shape.dispose());
      studio.dispose();
    },
  };
}
