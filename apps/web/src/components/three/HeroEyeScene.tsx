"use client";

import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useLoader } from "@react-three/fiber";
import { Environment, Lightformer, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { canUseWebGL, WebGLBoundary } from "./WebGLBoundary";

export type EyeCameraPreset = "overview" | "cornea" | "macula";

interface HeroEyeSceneProps {
  preset?: EyeCameraPreset;
  pupilDilation?: number; // 0.62 (constricted) -> 1.32 (dilated)
  paused?: boolean;
}

const CAMERA_PRESETS: Record<
  EyeCameraPreset,
  { pos: [number, number, number]; target: [number, number, number]; eyeRot: [number, number, number] }
> = {
  overview: {
    pos: [0.18, 0.22, 6.45],
    target: [0, 0, 0],
    eyeRot: [0.1, -0.62, 0],
  },
  cornea: {
    pos: [0.06, 0.06, 4.7],
    target: [0, 0, 1.15],
    eyeRot: [0.04, -0.1, 0],
  },
  macula: {
    pos: [0.35, 0.1, 5.75],
    target: [0, 0, -0.25],
    eyeRot: [0.08, -1.36, 0],
  },
};

const SCLERA_RADIUS = 1.76;
const FUNDUS_RADIUS = 1.66;
const CHOROID_RADIUS = 1.705;
const LIMBUS_THETA = 0.505;
const CUT_PHI_START = Math.PI * 1.28; // Opens +X side cutaway cleanly between 0.72*PI and 1.28*PI
const CUT_PHI_LENGTH = Math.PI * 1.44;
const LIMBUS_Z = SCLERA_RADIUS * Math.cos(LIMBUS_THETA); // ~1.54
const LIMBUS_R = SCLERA_RADIUS * Math.sin(LIMBUS_THETA); // ~0.852

/**
 * Generates a realistic 1024x512 organic sclera texture with branching
 * episcleral blood capillaries, warm tissue tones, and subtle limbal transition.
 */
function createScleraTexture(): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } {
  const w = 1024;
  const h = 512;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext("2d")!;

  // Organic off-white sclera base warming slightly toward the posterior
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0.0, "#dcd1c7");
  bg.addColorStop(0.28, "#ece6df");
  bg.addColorStop(0.62, "#e8ded6");
  bg.addColorStop(0.88, "#cfa49b");
  bg.addColorStop(1.0, "#a8645d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  bCtx.fillStyle = "#808080";
  bCtx.fillRect(0, 0, w, h);

  // Subtle tissue mottling & warm episcleral tone so veins read crisply
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < 420; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const r = 8 + rand() * 34;
    ctx.fillStyle = `rgba(178, 118, 108, ${0.025 + rand() * 0.035})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Organic branching episcleral capillary veins
  const drawBranch = (x: number, y: number, angle: number, len: number, width: number, depth: number) => {
    if (depth <= 0 || len < 6 || width < 0.25) return;
    const segs = 5;
    let cx = x;
    let cy = y;
    let a = angle;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    bCtx.beginPath();
    bCtx.moveTo(cx, cy);

    for (let s = 0; s < segs; s++) {
      a += (rand() - 0.5) * 0.42;
      cx += Math.cos(a) * (len / segs);
      cy += Math.sin(a) * (len / segs);
      ctx.lineTo(cx, cy);
      bCtx.lineTo(cx, cy);
    }
    const alpha = Math.min(0.62, 0.14 + width * 0.2);
    ctx.strokeStyle = `rgba(162, 48, 52, ${alpha})`;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.stroke();

    bCtx.strokeStyle = `rgba(215, 215, 215, ${Math.min(0.6, alpha)})`;
    bCtx.lineWidth = width * 1.1;
    bCtx.stroke();

    if (depth > 1) {
      drawBranch(cx, cy, a + 0.35 + rand() * 0.3, len * 0.72, width * 0.65, depth - 1);
      if (rand() > 0.35) {
        drawBranch(cx, cy, a - 0.35 - rand() * 0.3, len * 0.68, width * 0.62, depth - 1);
      }
    }
  };

  for (let i = 0; i < 46; i++) {
    const startX = rand() * w;
    const startY = h * (0.48 + rand() * 0.48);
    drawBranch(startX, startY, -Math.PI / 2 + (rand() - 0.5) * 1.15, 68 + rand() * 72, 1.6 + rand() * 1.4, 4);
  }
  for (let i = 0; i < 30; i++) {
    const startX = rand() * w;
    const startY = h * (0.04 + rand() * 0.34);
    drawBranch(startX, startY, Math.PI / 2 + (rand() - 0.5) * 1.1, 56 + rand() * 52, 1.2 + rand() * 1.0, 4);
  }

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.anisotropy = 4;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  return { map, bumpMap };
}

const IRIS_VERT = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;
  varying vec3 vViewPos;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }
`;

// Real photorealistic macro iris texture with parallax refraction, live pupil dilation,
// limbal darkening, and corneal light caustic crescent.
const IRIS_FRAG = /* glsl */ `
  uniform sampler2D uIrisMap;
  uniform float uDilation;
  uniform float uTime;
  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;
  varying vec3 vViewPos;

  void main() {
    vec2 centered = vUv - 0.5;
    float r = length(centered);

    // Subtle corneal refractive parallax simulating recessed anterior chamber depth
    vec3 viewDir = normalize(vViewPos);
    vec2 parallax = viewDir.xy * 0.032 * smoothstep(0.45, 0.05, r);
    vec2 uv = centered - parallax;

    // Live radial pupil dilation warp (expands pupil smoothly while anchoring outer limbus)
    float radius = length(uv);
    float outerR = 0.44;
    float pupilEdge = clamp(0.118 * uDilation, 0.06, 0.22);
    float origPupil = 0.118;
    float mappedR = radius < pupilEdge
      ? (radius / pupilEdge) * origPupil
      : origPupil + ((radius - pupilEdge) / max(0.001, outerR - pupilEdge)) * (outerR - origPupil);
    vec2 sampleUv = (radius > 0.0001 ? normalize(uv) * mappedR : vec2(0.0)) + 0.5;

    vec3 irisCol = texture2D(uIrisMap, clamp(sampleUv, 0.0, 1.0)).rgb;

    // Darken deep inner pupil smoothly to velvety black
    float pupilMask = smoothstep(pupilEdge - 0.012, pupilEdge + 0.015, radius);
    irisCol *= pupilMask;

    // Soft anatomical limbal ring fade into anterior sclera
    float limbus = smoothstep(0.445, 0.355, radius);
    irisCol = mix(vec3(0.03, 0.05, 0.08), irisCol, limbus);

    // Moving crescent caustic focused through curved cornea dome
    vec2 lightOff = normalize(vec2(-0.65, -0.55));
    float caustic = smoothstep(0.32, 0.0, length(centered - lightOff * 0.16)) * smoothstep(pupilEdge, pupilEdge + 0.09, radius);
    vec3 causticGlow = vec3(0.55, 0.85, 1.0) * caustic * (0.28 + 0.05 * sin(uTime * 1.4));

    // Faint inner iris shadow from upper orbital rim
    float rimShade = smoothstep(0.48, -0.25, centered.y);
    irisCol = irisCol * (0.76 + 0.34 * rimShade) + causticGlow * pupilMask;

    float alpha = smoothstep(0.46, 0.41, radius);
    gl_FragColor = vec4(irisCol, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const LASER_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const LASER_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;
  void main() {
    float sweep = 0.5 + sin(uTime * 0.95) * 0.32;
    float core = smoothstep(0.018, 0.0, abs(vUv.y - sweep));
    float halo = smoothstep(0.15, 0.0, abs(vUv.y - sweep)) * 0.2;
    float tick = smoothstep(0.95, 1.0, sin(vUv.x * 96.0)) * 0.14;
    float edge = smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.88, vUv.x)
               * smoothstep(0.0, 0.1, vUv.y) * smoothstep(1.0, 0.9, vUv.y);
    float alpha = (core * 0.65 + halo + tick * halo) * edge;
    vec3 col = mix(vec3(0.08, 0.58, 0.88), vec3(0.75, 0.94, 1.0), core);
    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const BEAM_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;
  void main() {
    float pulse = 0.84 + 0.16 * sin(uTime * 2.1);
    float core = smoothstep(0.12, 0.0, abs(vUv.x - 0.5)) * 0.5;
    float wide = smoothstep(0.45, 0.0, abs(vUv.x - 0.5)) * 0.14;
    float fade = smoothstep(0.0, 0.18, vUv.y) * smoothstep(1.0, 0.2, vUv.y);
    vec3 col = mix(vec3(0.12, 0.62, 0.92), vec3(0.78, 0.95, 1.0), core);
    gl_FragColor = vec4(col, (core + wide) * fade * pulse * 0.45);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function RealisticEyeRig({
  preset,
  pupilDilation,
  paused,
}: {
  preset: EyeCameraPreset;
  pupilDilation: number;
  paused: boolean;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const scanRef = useRef<THREE.Mesh>(null);
  const dustRef = useRef<THREE.Points>(null);

  const [irisMap, fundusMap] = useLoader(THREE.TextureLoader, [
    "/images/iris-uv-map.jpg",
    "/images/retinal-fundus-macro.jpg",
  ]);
  const sclera = useMemo(() => createScleraTexture(), []);

  useEffect(() => {
    irisMap.colorSpace = THREE.SRGBColorSpace;
    irisMap.anisotropy = 8;
    fundusMap.colorSpace = THREE.SRGBColorSpace;
    fundusMap.anisotropy = 8;
    return () => {
      sclera.map.dispose();
      sclera.bumpMap.dispose();
    };
  }, [irisMap, fundusMap, sclera]);

  const irisMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          uIrisMap: { value: irisMap },
          uDilation: { value: pupilDilation },
          uTime: { value: 0 },
        },
        vertexShader: IRIS_VERT,
        fragmentShader: IRIS_FRAG,
        transparent: true,
        side: THREE.DoubleSide,
      }),
    [irisMap], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const laserMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { uTime: { value: 0 } },
        vertexShader: LASER_VERT,
        fragmentShader: LASER_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      }),
    [],
  );

  const beamMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { uTime: { value: 0 } },
        vertexShader: LASER_VERT,
        fragmentShader: BEAM_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      }),
    [],
  );

  // Curved organic optic nerve tube attached strictly to exterior posterior pole (-Z)
  const nerveGeo = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.22, -0.06, -1.73),
      new THREE.Vector3(-0.34, -0.14, -2.3),
      new THREE.Vector3(-0.56, -0.26, -3.02),
    ]);
    return new THREE.TubeGeometry(curve, 24, 0.23, 24, false);
  }, []);

  // Exact anatomical cross-section meridian wall caps bridging inner retina (1.66)
  // to outer sclera (1.76) INSIDE the rotated sclera coordinate frame (rotation.y = phi)
  const cutEdgeCapGeo = useMemo(() => {
    return new THREE.RingGeometry(
      FUNDUS_RADIUS,
      SCLERA_RADIUS,
      64,
      1,
      Math.PI / 2 + LIMBUS_THETA,
      Math.PI - LIMBUS_THETA,
    );
  }, []);

  const dustPositions = useMemo(() => {
    const count = 260;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 2.6 + (i % 13) * 0.2;
      const theta = i * 2.39996;
      const phi = Math.acos(1 - (2 * ((i * 59) % count)) / count);
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);
    }
    return pos;
  }, []);

  useEffect(() => {
    return () => {
      irisMat.dispose();
      laserMat.dispose();
      beamMat.dispose();
      nerveGeo.dispose();
      cutEdgeCapGeo.dispose();
    };
  }, [irisMat, laserMat, beamMat, nerveGeo, cutEdgeCapGeo]);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    const t = paused ? 0.6 : state.clock.elapsedTime;
    irisMat.uniforms.uTime.value = t;
    irisMat.uniforms.uDilation.value = THREE.MathUtils.lerp(
      irisMat.uniforms.uDilation.value,
      pupilDilation,
      dt * 4,
    );
    laserMat.uniforms.uTime.value = t;
    beamMat.uniforms.uTime.value = t;

    const target = CAMERA_PRESETS[preset];
    if (groupRef.current) {
      const swayY = paused ? 0 : Math.sin(t * 0.35) * 0.05;
      const swayX = paused ? 0 : Math.cos(t * 0.25) * 0.025;
      const ry = target.eyeRot[1] + state.pointer.x * 0.14 + swayY;
      const rx = target.eyeRot[0] - state.pointer.y * 0.09 + swayX;
      groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, ry, dt * 2.8);
      groupRef.current.rotation.x = THREE.MathUtils.lerp(groupRef.current.rotation.x, rx, dt * 2.8);
    }
    if (scanRef.current && !paused) {
      scanRef.current.position.z = -0.58 + Math.sin(t * 0.95) * 0.55;
    }
    if (dustRef.current && !paused) {
      dustRef.current.rotation.y += dt * 0.02;
    }
  });

  return (
    <group scale={0.94}>
      {/* Subtle floating tear/micro-optic dust */}
      <points ref={dustRef}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[dustPositions, 3]} />
        </bufferGeometry>
        <pointsMaterial
          color="#bae6fd"
          size={0.018}
          transparent
          opacity={0.32}
          sizeAttenuation
          depthWrite={false}
        />
      </points>

      <group ref={groupRef} rotation={CAMERA_PRESETS.overview.eyeRot}>
        {/* Anatomical hemisphere oriented along +Z (rotateX +PI/2 maps pole theta=0 -> +Z) */}
        <group rotation={[Math.PI / 2, 0, 0]}>
          {/* 1. Outer organic veined sclera shell — clean circular limbal opening at +Z & side cutaway on +X */}
          <mesh>
            <sphereGeometry
              args={[SCLERA_RADIUS, 80, 64, CUT_PHI_START, CUT_PHI_LENGTH, LIMBUS_THETA, Math.PI - LIMBUS_THETA]}
            />
            <meshPhysicalMaterial
              map={sclera.map}
              bumpMap={sclera.bumpMap}
              bumpScale={0.022}
              roughness={0.26}
              metalness={0.0}
              clearcoat={0.85}
              clearcoatRoughness={0.12}
              sheen={0.4}
              sheenColor="#fca5a5"
              side={THREE.FrontSide}
            />
          </mesh>

          {/* 2. Deep crimson vascular choroid mid-shell giving genuine wall thickness */}
          <mesh>
            <sphereGeometry
              args={[CHOROID_RADIUS, 64, 48, CUT_PHI_START, CUT_PHI_LENGTH, LIMBUS_THETA + 0.01, Math.PI - LIMBUS_THETA - 0.01]}
            />
            <meshStandardMaterial color="#5c1a1a" roughness={0.62} metalness={0.04} side={THREE.BackSide} />
          </mesh>

          {/* 3. Real ultra-widefield retinal fundus photography lining the posterior cup */}
          <mesh>
            <sphereGeometry
              args={[FUNDUS_RADIUS, 72, 56, CUT_PHI_START, CUT_PHI_LENGTH, LIMBUS_THETA + 0.025, Math.PI - LIMBUS_THETA - 0.025]}
            />
            <meshStandardMaterial
              map={fundusMap}
              roughness={0.54}
              metalness={0.02}
              emissive="#5c2111"
              emissiveIntensity={0.34}
              side={THREE.BackSide}
            />
          </mesh>

          {/* 4. Exact meridian cross-section wall caps INSIDE the same coordinate frame */}
          <mesh geometry={cutEdgeCapGeo} rotation={[0, CUT_PHI_START, 0]}>
            <meshStandardMaterial color="#8f3630" roughness={0.52} metalness={0.04} side={THREE.DoubleSide} />
          </mesh>
          <mesh geometry={cutEdgeCapGeo} rotation={[0, CUT_PHI_START + CUT_PHI_LENGTH, 0]}>
            <meshStandardMaterial color="#8f3630" roughness={0.52} metalness={0.04} side={THREE.DoubleSide} />
          </mesh>

          {/* 5. Glossy physical wet corneal dome (zero multi-pass transmission stalls, crisp catchlights!) */}
          <mesh position={[0, 1.38, 0]} scale={[1, 0.72, 1]}>
            <sphereGeometry args={[0.91, 64, 48, 0, Math.PI * 2, 0, Math.PI * 0.42]} />
            <meshPhysicalMaterial
              color="#e0f2fe"
              roughness={0.03}
              metalness={0.06}
              ior={1.376}
              clearcoat={1.0}
              clearcoatRoughness={0.02}
              reflectivity={0.9}
              envMapIntensity={1.65}
              transparent
              opacity={0.22}
              depthWrite={false}
            />
          </mesh>
        </group>

        {/* Dark pigmented uveal/ciliary recess behind the iris edge */}
        <mesh position={[0, 0, LIMBUS_Z - 0.1]}>
          <ringGeometry args={[0.72, 0.89, 64]} />
          <meshStandardMaterial color="#0b0f17" roughness={0.78} side={THREE.DoubleSide} />
        </mesh>

        {/* Recessed concave photorealistic human iris with parallax refraction + live pupil dilation */}
        <mesh position={[0, 0, LIMBUS_Z - 0.06]} material={irisMat}>
          <circleGeometry args={[0.86, 72]} />
        </mesh>

        {/* Crystalline lens sitting cleanly behind the iris pupil */}
        <mesh position={[0, 0, 1.18]} scale={[1, 1, 0.42]}>
          <sphereGeometry args={[0.42, 36, 28]} />
          <meshPhysicalMaterial
            color="#e0f2fe"
            roughness={0.06}
            clearcoat={1.0}
            clearcoatRoughness={0.04}
            transparent
            opacity={0.28}
            depthWrite={false}
          />
        </mesh>

        {/* Delicate wet limbal blend ring sealing sclera smoothly into the corneal dome */}
        <mesh position={[0, 0, LIMBUS_Z - 0.01]}>
          <torusGeometry args={[LIMBUS_R, 0.018, 16, 96]} />
          <meshPhysicalMaterial
            color="#2b3444"
            roughness={0.18}
            clearcoat={0.9}
            clearcoatRoughness={0.05}
            transparent
            opacity={0.62}
          />
        </mesh>

        {/* Curved organic optic nerve sheath (starts flush on exterior back sclera) */}
        <mesh geometry={nerveGeo}>
          <meshStandardMaterial color="#d8b59a" roughness={0.58} metalness={0.02} />
        </mesh>

        {/* Fine red ophthalmic artery & blue vein wrapping OUTSIDE along optic nerve */}
        <mesh position={[-0.35, -0.06, -2.38]} rotation={[Math.PI * 0.46, 0, 0.24]}>
          <cylinderGeometry args={[0.026, 0.036, 1.25, 16]} />
          <meshStandardMaterial color="#b91c1c" roughness={0.38} />
        </mesh>
        <mesh position={[-0.46, -0.19, -2.38]} rotation={[Math.PI * 0.46, 0, 0.28]}>
          <cylinderGeometry args={[0.024, 0.032, 1.25, 16]} />
          <meshStandardMaterial color="#1d4ed8" roughness={0.4} />
        </mesh>

        {/* Sweeping near-infrared OCT optical cross-section scan plane */}
        <mesh ref={scanRef} position={[0, 0, -0.58]} material={laserMat}>
          <planeGeometry args={[3.0, 2.55]} />
        </mesh>

        {/* Incoming axial OCT coherence beam converging through pupil to macula */}
        <mesh position={[0, 0, 0.96]} rotation={[Math.PI / 2, 0, 0]} material={beamMat}>
          <planeGeometry args={[0.42, 4.15]} />
        </mesh>
        <mesh position={[0, 0, 0.96]} rotation={[Math.PI / 2, Math.PI / 2, 0]} material={beamMat}>
          <planeGeometry args={[0.42, 4.15]} />
        </mesh>

        {/* Minimal precision optical reticle hairline */}
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[2.16, 0.004, 12, 160]} />
          <meshBasicMaterial color="#38bdf8" transparent opacity={0.28} />
        </mesh>
      </group>
    </group>
  );
}

function CameraController({
  preset,
  isUserDragging,
}: {
  preset: EyeCameraPreset;
  isUserDragging: React.MutableRefObject<boolean>;
}) {
  const goalVec = useMemo(() => new THREE.Vector3(), []);
  const targetVec = useMemo(() => new THREE.Vector3(), []);
  const lastPreset = useRef<EyeCameraPreset>(preset);
  const animating = useRef(true);

  useEffect(() => {
    if (lastPreset.current !== preset) {
      lastPreset.current = preset;
      isUserDragging.current = false;
      animating.current = true;
    }
  }, [preset, isUserDragging]);

  useFrame((state, delta) => {
    if (isUserDragging.current || !animating.current) return;
    const dt = Math.min(delta, 0.05);
    const goal = CAMERA_PRESETS[preset];
    goalVec.set(...goal.pos);
    targetVec.set(...goal.target);
    state.camera.position.lerp(goalVec, dt * 3.0);
    if (state.camera.position.distanceTo(goalVec) < 0.015) {
      state.camera.position.copy(goalVec);
      animating.current = false;
    }
    state.camera.lookAt(targetVec);
  });
  return null;
}

export function HeroEyeScene({
  preset = "overview",
  pupilDilation = 0.95,
  paused = false,
}: HeroEyeSceneProps) {
  const [mounted, setMounted] = useState(false);
  const [webglOk, setWebglOk] = useState(true);
  const [reduced, setReduced] = useState(false);
  const isUserDragging = useRef(false);

  useEffect(() => {
    setMounted(true);
    setWebglOk(canUseWebGL());
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  const fallback = (
    <img
      src="/images/eye-slit-lamp-macro.jpg"
      alt="Macro studio slit-lamp photograph of a real human eye"
      className="h-full w-full rounded-2xl object-cover"
    />
  );

  if (!mounted || !webglOk) return fallback;

  return (
    <WebGLBoundary fallback={fallback}>
      <div className="h-full w-full" aria-label="Interactive photorealistic 3D human eye anatomy">
        <Canvas
          dpr={[1, 2]}
          camera={{ position: CAMERA_PRESETS.overview.pos, fov: 38 }}
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.08,
            powerPreference: "high-performance",
          }}
        >
          <Environment resolution={256} frames={1}>
            <Lightformer form="rect" intensity={3.2} position={[3, 3.5, 4]} scale={[3, 5, 1]} color="#f8fafc" />
            <Lightformer form="circle" intensity={2.4} position={[-4.5, 1.5, 2]} scale={3} color="#bae6fd" />
            <Lightformer form="rect" intensity={1.8} position={[0, -3.5, 3]} scale={[6, 1.2, 1]} color="#fed7aa" />
            <Lightformer form="ring" intensity={1.4} position={[0, 4, -2]} scale={4} color="#38bdf8" />
          </Environment>
          <ambientLight intensity={0.42} color="#e2e8f0" />
          <directionalLight position={[4.5, 4, 5]} intensity={2.5} color="#fff7ed" />
          <directionalLight position={[-4, 1, -2.5]} intensity={1.5} color="#38bdf8" />
          <pointLight position={[0.4, 0, -1.1]} intensity={3.2} color="#f59e0b" distance={5} />
          <Suspense fallback={null}>
            <RealisticEyeRig preset={preset} pupilDilation={pupilDilation} paused={paused || reduced} />
          </Suspense>
          <CameraController preset={preset} isUserDragging={isUserDragging} />
          <OrbitControls
            enableZoom={false}
            enablePan={false}
            enableDamping
            dampingFactor={0.07}
            minPolarAngle={Math.PI * 0.25}
            maxPolarAngle={Math.PI * 0.75}
            onStart={() => {
              isUserDragging.current = true;
            }}
          />
        </Canvas>
      </div>
    </WebGLBoundary>
  );
}
