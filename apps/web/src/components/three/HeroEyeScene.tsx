"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Environment, Lightformer, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { canUseWebGL, WebGLBoundary } from "./WebGLBoundary";

function createIrisTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const cx = size / 2;
  const cy = size / 2;

  ctx.fillStyle = "#08121e";
  ctx.fillRect(0, 0, size, size);

  // Outer limbal dark ring to iris stroma gradient
  const grad = ctx.createRadialGradient(cx, cy, size * 0.14, cx, cy, size * 0.49);
  grad.addColorStop(0.0, "#020408");
  grad.addColorStop(0.22, "#c28f4e");
  grad.addColorStop(0.36, "#4d7c99");
  grad.addColorStop(0.76, "#1f4f6b");
  grad.addColorStop(0.92, "#0b1a29");
  grad.addColorStop(1.0, "#04080f");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, size * 0.49, 0, Math.PI * 2);
  ctx.fill();

  // Radial iris crypt fibers
  for (let i = 0; i < 320; i++) {
    const angle = (i / 320) * Math.PI * 2 + Math.sin(i * 1.7) * 0.015;
    const innerR = size * (0.17 + (i % 5) * 0.008);
    const outerR = size * (0.43 + Math.sin(i * 3.1) * 0.035);
    ctx.strokeStyle =
      i % 7 === 0 ? "rgba(245, 198, 120, 0.28)" : "rgba(125, 211, 252, 0.22)";
    ctx.lineWidth = 1.2 + (i % 3) * 0.5;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(angle) * innerR, cy + Math.sin(angle) * innerR);
    ctx.lineTo(
      cx + Math.cos(angle + 0.03) * outerR,
      cy + Math.sin(angle + 0.03) * outerR,
    );
    ctx.stroke();
  }

  // Deep pupil center
  ctx.fillStyle = "#010205";
  ctx.beginPath();
  ctx.arc(cx, cy, size * 0.16, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const LASER_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const LASER_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uColor;
  varying vec2 vUv;

  void main() {
    float centerY = 0.5 + sin(uTime * 1.15) * 0.34;
    float line = smoothstep(0.045, 0.0, abs(vUv.y - centerY));
    float halo = smoothstep(0.28, 0.0, abs(vUv.y - centerY)) * 0.35;
    float gridX = smoothstep(0.92, 1.0, sin(vUv.x * 80.0)) * 0.25;
    float edgeFade = smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.88, vUv.x);
    float edgeFadeY = smoothstep(0.0, 0.1, vUv.y) * smoothstep(1.0, 0.9, vUv.y);
    float alpha = (line * 0.95 + halo + gridX * halo) * edgeFade * edgeFadeY;
    vec3 col = mix(uColor * 0.55, vec3(0.82, 0.97, 1.0), line);
    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const RETINA_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;

  float vessel(vec2 uv, float freq, float amp, float offset) {
    float d = abs(uv.y - (offset + sin(uv.x * freq + offset * 4.0) * amp));
    return smoothstep(0.012, 0.0, d);
  }

  void main() {
    vec2 c = vUv - 0.5;
    float r = length(c);
    float macula = smoothstep(0.16, 0.0, r);
    float scan = smoothstep(0.03, 0.0, abs(vUv.y - (0.5 + sin(uTime * 1.15) * 0.34)));

    vec3 base = mix(vec3(0.06, 0.13, 0.20), vec3(0.45, 0.16, 0.12), smoothstep(0.55, 0.05, r));
    vec3 foveaGlow = vec3(0.96, 0.62, 0.08) * macula * 0.45;
    float v1 = vessel(vUv, 9.0, 0.08, 0.32) + vessel(vUv, 8.0, 0.09, 0.68);
    float v2 = vessel(vUv, 14.0, 0.05, 0.44) + vessel(vUv, 12.0, 0.06, 0.58);
    vec3 vessels = vec3(0.95, 0.35, 0.45) * clamp(v1 + v2 * 0.6, 0.0, 1.0) * 0.5;
    vec3 scanLight = vec3(0.22, 0.74, 0.97) * scan * 1.1;

    gl_FragColor = vec4(base + foveaGlow + vessels + scanLight, 0.95);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function AnatomicalEyeRig({ reducedMotion }: { reducedMotion: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const scanRef = useRef<THREE.Mesh>(null);
  const ringRef = useRef<THREE.Mesh>(null);
  const pointsRef = useRef<THREE.Points>(null);

  const irisTex = useMemo(() => createIrisTexture(), []);
  useEffect(() => {
    return () => {
      irisTex.dispose();
    };
  }, [irisTex]);

  const laserMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          uTime: { value: 0 },
          uColor: { value: new THREE.Color("#38bdf8") },
        },
        vertexShader: LASER_VERT,
        fragmentShader: LASER_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      }),
    [],
  );

  const retinaMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { uTime: { value: 0 } },
        vertexShader: LASER_VERT,
        fragmentShader: RETINA_FRAG,
        transparent: true,
        side: THREE.BackSide,
      }),
    [],
  );

  useEffect(() => {
    return () => {
      laserMat.dispose();
      retinaMat.dispose();
    };
  }, [laserMat, retinaMat]);

  const particlePositions = useMemo(() => {
    const count = 420;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 2.4 + (i % 19) * 0.14;
      const theta = i * 2.39996;
      const phi = Math.acos(1 - (2 * ((i * 73) % count)) / count);
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);
    }
    return pos;
  }, []);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    const t = reducedMotion ? 0.5 : state.clock.elapsedTime;
    laserMat.uniforms.uTime.value = t;
    retinaMat.uniforms.uTime.value = t;

    if (groupRef.current) {
      const targetY = -0.58 + state.pointer.x * 0.22 + (reducedMotion ? 0 : Math.sin(t * 0.28) * 0.08);
      const targetX = 0.14 - state.pointer.y * 0.14;
      groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, targetY, dt * 3.0);
      groupRef.current.rotation.x = THREE.MathUtils.lerp(groupRef.current.rotation.x, targetX, dt * 3.0);
    }
    if (scanRef.current && !reducedMotion) {
      scanRef.current.position.z = -0.35 + Math.sin(t * 1.15) * 0.65;
    }
    if (ringRef.current && !reducedMotion) {
      ringRef.current.rotation.z += dt * 0.12;
    }
    if (pointsRef.current && !reducedMotion) {
      pointsRef.current.rotation.y += dt * 0.035;
    }
  });

  return (
    <group>
      {/* Orbital precision vitreous particles */}
      <points ref={pointsRef}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[particlePositions, 3]} />
        </bufferGeometry>
        <pointsMaterial
          color="#7dd3fc"
          size={0.025}
          transparent
          opacity={0.48}
          sizeAttenuation
          depthWrite={false}
        />
      </points>

      {/* Main anatomical eye cutaway rig */}
      <group ref={groupRef} rotation={[0.14, -0.58, 0]}>
        {/* Outer sclera cutaway shell (3/4 globe exposing layered posterior retina) */}
        <mesh>
          <sphereGeometry args={[1.75, 64, 48, Math.PI * 0.18, Math.PI * 1.64, 0.12, Math.PI - 0.24]} />
          <meshStandardMaterial
            color="#d8e2ee"
            roughness={0.34}
            metalness={0.08}
            transparent
            opacity={0.28}
            side={THREE.DoubleSide}
          />
        </mesh>

        {/* Inner posterior retinal cup with custom fovea/vessel/laser GLSL shader */}
        <mesh material={retinaMat}>
          <sphereGeometry args={[1.66, 64, 48, Math.PI * 0.1, Math.PI * 1.8, 0.2, Math.PI - 0.4]} />
        </mesh>

        {/* Outer choroid wireframe precision shell */}
        <mesh ref={ringRef} rotation={[0, 0, 0.2]}>
          <sphereGeometry args={[1.82, 28, 20]} />
          <meshBasicMaterial color="#38bdf8" wireframe transparent opacity={0.08} />
        </mesh>

        {/* Anterior precision corneal dome */}
        <mesh position={[0, 0, 1.56]} scale={[1, 1, 0.56]}>
          <sphereGeometry args={[0.88, 48, 32, 0, Math.PI * 2, 0, Math.PI * 0.58]} />
          <meshPhysicalMaterial
            color="#bae6fd"
            roughness={0.06}
            metalness={0.0}
            transmission={0.78}
            thickness={0.45}
            ior={1.38}
            clearcoat={1.0}
            clearcoatRoughness={0.05}
            transparent
            opacity={0.85}
          />
        </mesh>

        {/* Procedural radial iris plane */}
        <mesh position={[0, 0, 1.52]}>
          <circleGeometry args={[0.8, 64]} />
          <meshStandardMaterial map={irisTex} roughness={0.55} metalness={0.12} />
        </mesh>

        {/* Crystalline lens */}
        <mesh position={[0, 0, 1.24]} scale={[1, 1, 0.44]}>
          <sphereGeometry args={[0.46, 36, 24]} />
          <meshPhysicalMaterial
            color="#e0f2fe"
            roughness={0.08}
            transmission={0.86}
            ior={1.41}
            transparent
            opacity={0.65}
          />
        </mesh>

        {/* Precision limbal measurement ring */}
        <mesh position={[0, 0, 1.54]}>
          <torusGeometry args={[0.83, 0.018, 16, 96]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#38bdf8"
            emissiveIntensity={1.6}
            toneMapped={false}
          />
        </mesh>

        {/* Posterior optic nerve stalk */}
        <mesh position={[0.35, -0.1, -1.96]} rotation={[Math.PI / 2 - 0.08, 0, -0.22]}>
          <cylinderGeometry args={[0.26, 0.34, 1.15, 32]} />
          <meshStandardMaterial color="#f59e0b" roughness={0.45} metalness={0.1} transparent opacity={0.78} />
        </mesh>

        {/* Volumetric OCT horizontal coherence laser scan plane */}
        <mesh ref={scanRef} position={[0, 0, -0.35]} material={laserMat}>
          <planeGeometry args={[3.5, 2.9]} />
        </mesh>

        {/* Optical reticle rings */}
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[2.18, 0.008, 12, 120]} />
          <meshBasicMaterial color="#38bdf8" transparent opacity={0.35} />
        </mesh>
        <mesh rotation={[Math.PI / 2.2, 0.35, 0]}>
          <torusGeometry args={[2.45, 0.006, 12, 120]} />
          <meshBasicMaterial color="#14b8a6" transparent opacity={0.22} />
        </mesh>
      </group>
    </group>
  );
}

export function HeroEyeScene() {
  const [mounted, setMounted] = useState(false);
  const [webglOk, setWebglOk] = useState(true);
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    setMounted(true);
    setWebglOk(canUseWebGL());
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  const fallback = (
    <div className="relative h-full w-full overflow-hidden">
      <img
        src="/images/macro-iris-clinical.jpg"
        alt="Macro clinical view of the human cornea and iris"
        className="h-full w-full object-cover opacity-80"
      />
    </div>
  );

  if (!mounted || !webglOk) return fallback;

  return (
    <WebGLBoundary fallback={fallback}>
      <div className="h-full w-full" aria-label="Interactive 3D anatomical eye and OCT laser sweep">
        <Canvas
          dpr={[1, 1.5]}
          camera={{ position: [0, 0.2, 5.7], fov: 42 }}
          gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        >
          <Environment resolution={256} frames={1}>
            <Lightformer form="rect" intensity={2.2} position={[4, 4, 4]} scale={[8, 4, 1]} color="#e0f2fe" />
            <Lightformer form="circle" intensity={1.8} position={[-5, 2, -2]} scale={5} color="#38bdf8" />
            <Lightformer form="rect" intensity={1.1} position={[0, -4, 2]} scale={[8, 2, 1]} color="#f59e0b" />
          </Environment>
          <ambientLight intensity={0.35} />
          <directionalLight position={[4, 4, 5]} intensity={2.2} color="#f8fafc" />
          <directionalLight position={[-4, -1, -3]} intensity={1.4} color="#38bdf8" />
          <pointLight position={[0, 0, -1.2]} intensity={2.8} color="#f59e0b" distance={5} />
          <AnatomicalEyeRig reducedMotion={reduced} />
          <OrbitControls
            enableZoom={false}
            enablePan={false}
            enableDamping
            dampingFactor={0.08}
            minPolarAngle={Math.PI * 0.28}
            maxPolarAngle={Math.PI * 0.72}
          />
        </Canvas>
      </div>
    </WebGLBoundary>
  );
}
