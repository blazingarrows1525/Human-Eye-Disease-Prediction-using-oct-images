import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

/** A lit room for things to stand in. The page shows through wherever there is nothing, except for the shadows. */
export function makeStudio(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, { fov = 28, light = [3, 9, 6] as [number, number, number], spread = 8 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, alpha: true, antialias: true });
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  const baker = new THREE.PMREMGenerator(renderer);
  const surroundings = baker.fromScene(new RoomEnvironment(), 0.04);
  baker.dispose();
  scene.environment = surroundings.texture;
  scene.environmentIntensity = 0.5;

  const sun = new THREE.DirectionalLight("#fff6ea", 1.7);
  sun.position.set(...light);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 9;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  Object.assign(sun.shadow.camera, { left: -spread, right: spread, top: spread, bottom: -spread, near: 1, far: 40 });
  scene.add(sun, sun.target);

  const camera = new THREE.PerspectiveCamera(fov, 1, 0.1, 200);
  const size = new THREE.Vector2();

  return {
    renderer,
    scene,
    camera,
    sun,
    /** Call before drawing. The canvas already has its size; three only has to hear about it. */
    fit(aspect: number) {
      if (size.x !== canvas.width || size.y !== canvas.height) {
        size.set(canvas.width, canvas.height);
        renderer.setSize(size.x, size.y, false);
      }
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
    },
    dispose() {
      scene.traverse((thing) => {
        if (!(thing instanceof THREE.Mesh)) return;
        thing.geometry.dispose();
        for (const material of [thing.material].flat() as THREE.Material[]) {
          for (const value of Object.values(material)) if (value instanceof THREE.Texture) value.dispose();
          material.dispose();
        }
      });
      surroundings.dispose();
      renderer.dispose();
    },
  };
}

/** A floor that shows nothing but the shadows on it. */
export function shadowFloor(size: number, opacity = 0.2) {
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.ShadowMaterial({ color: "#10252c", opacity }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  return floor;
}

/** Moves a number toward another like a spring without the bounce, at the same speed on every screen. */
export const ease = (from: number, to: number, dt: number, speed = 9) => {
  const next = to + (from - to) * Math.exp(-speed * dt);
  return Math.abs(next - to) < 0.0002 ? to : next;
};
