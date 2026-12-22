"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Environment, Lightformer, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { RETINAL_LAYERS, type RetinalLayer } from "@/lib/content";
import { canUseWebGL, WebGLBoundary } from "./WebGLBoundary";

interface Props {
  explodeFactor: number; // 0 to 1
  activeCondition: string; // NORMAL | CNV | DME | DRUSEN | MH | CSR | ERM | RVO
  affectedLayers: string[];
  selectedLayerId: string | null;
  onSelectLayer?: (layer: RetinalLayer) => void;
}

function buildFovealSlabGeometry(
  width: number,
  depth: number,
  thickness: number,
  dipStrength: number,
  isDrusenLayer: boolean,
  hasDrusen: boolean,
  hasHole: boolean,
): THREE.BufferGeometry {
  const geo = new THREE.BoxGeometry(width, thickness, depth, 44, 1, 18);
  const pos = geo.attributes.position as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = x / (width * 0.5);
    const nz = z / (depth * 0.5);

    // Smooth foveal pit depression centered at origin
    const pit = Math.exp(-(nx * nx * 6.5 + nz * nz * 2.2)) * dipStrength;
    let deltaY = -pit;

    if (hasDrusen && isDrusenLayer) {
      const m1 = Math.exp(-(((nx + 0.34) * (nx + 0.34)) * 22 + nz * nz * 8)) * 0.22;
      const m2 = Math.exp(-(((nx - 0.1) * (nx - 0.1)) * 26 + nz * nz * 9)) * 0.17;
      const m3 = Math.exp(-(((nx - 0.42) * (nx - 0.42)) * 20 + nz * nz * 8)) * 0.2;
      deltaY += m1 + m2 + m3;
    }

    if (hasHole && Math.abs(nx) < 0.16 && Math.abs(nz) < 0.45) {
      deltaY -= 0.18 * (1.0 - Math.abs(nx) / 0.16);
    }

    // Subtle tissue curvature
    const curve = -0.14 * nx * nx;
    pos.setY(i, y + deltaY + curve);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates an organic OCT speckle + micro-striation tissue texture for each histological slab
 * so the 10-layer retina reads as translucent optical microscopy rather than flat solid plastic.
 */
function createHistologyTexture(hex: string, seedOffset: number): THREE.CanvasTexture {
  const w = 256;
  const h = 128;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = hex;
  ctx.fillRect(0, 0, w, h);

  let seed = 9187 + seedOffset * 419;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Horizontal laminar OCT striations
  for (let y = 0; y < h; y += 2) {
    const shade = (rand() - 0.5) * 0.22;
    ctx.fillStyle = shade > 0 ? `rgba(255,255,255,${shade})` : `rgba(0,0,0,${-shade})`;
    ctx.fillRect(0, y, w, 1 + (rand() > 0.65 ? 1 : 0));
  }
  // Fine multiplicative cellular speckle grain
  for (let i = 0; i < 2400; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const r = 0.6 + rand() * 1.4;
    ctx.fillStyle = rand() > 0.5 ? "rgba(255,255,255,0.16)" : "rgba(0,0,0,0.22)";
    ctx.fillRect(x, y, r, r);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 1);
  return tex;
}

function RetinalStack({
  explodeFactor,
  activeCondition,
  affectedLayers,
  selectedLayerId,
  onSelectLayer,
}: Props) {
  const groupRef = useRef<THREE.Group>(null);
  const totalThickness = RETINAL_LAYERS.reduce((acc, l) => acc + l.thickness_um, 0);

  const normalizedLayers = useMemo(() => {
    let cursorY = 1.1;
    const scale = 2.0 / totalThickness;
    return RETINAL_LAYERS.map((layer, index) => {
      const h = Math.max(0.055, layer.thickness_um * scale);
      const baseCenterY = cursorY - h * 0.5;
      cursorY -= h + 0.015;
      const dip = index < 6 ? 0.28 * (1 - index / 7.5) : 0.04;
      return { layer, index, h, baseCenterY, dip };
    });
  }, [totalThickness]);

  const hasDrusen = activeCondition === "DRUSEN";
  const hasDme = activeCondition === "DME" || activeCondition === "RVO";
  const hasCnv = activeCondition === "CNV";
  const hasCsr = activeCondition === "CSR";
  const hasErm = activeCondition === "ERM";
  const hasHole = activeCondition === "MH";

  const geometries = useMemo(() => {
    return normalizedLayers.map(({ layer, h, dip }) =>
      buildFovealSlabGeometry(
        5.8,
        2.3,
        h,
        dip,
        layer.id === "RPE" || layer.id === "EZ",
        hasDrusen,
        hasHole && ["ILM", "RNFL", "GCL", "IPL", "INL"].includes(layer.id),
      ),
    );
  }, [normalizedLayers, hasDrusen, hasHole]);

  const textures = useMemo(() => {
    return normalizedLayers.map(({ layer }, i) => createHistologyTexture(layer.color, i));
  }, [normalizedLayers]);

  useEffect(() => {
    return () => {
      geometries.forEach((g) => g.dispose());
    };
  }, [geometries]);

  useEffect(() => {
    return () => {
      textures.forEach((t) => t.dispose());
    };
  }, [textures]);

  useFrame((state, delta) => {
    if (!groupRef.current) return;
    const dt = Math.min(delta, 0.05);
    const gentle = Math.sin(state.clock.elapsedTime * 0.35) * 0.05;
    groupRef.current.rotation.y = THREE.MathUtils.lerp(
      groupRef.current.rotation.y,
      -0.22 + gentle,
      dt * 2,
    );
  });

  const cystPositions: [number, number, number, number][] = [
    [-0.55, 0.16, 0.32, 0.21],
    [-0.1, 0.22, 0.18, 0.27],
    [0.42, 0.18, 0.28, 0.23],
    [0.85, 0.12, -0.1, 0.16],
    [-0.9, 0.11, -0.16, 0.15],
  ];

  return (
    <group ref={groupRef} position={[0, 0.08, 0]}>
      {normalizedLayers.map(({ layer, index, baseCenterY }, i) => {
        const isAffected = affectedLayers.includes(layer.id);
        const isSelected = selectedLayerId === layer.id;
        const spreadOffset = (4.5 - index) * explodeFactor * 0.24;
        const yPos = baseCenterY + spreadOffset;

        return (
          <mesh
            key={layer.id}
            geometry={geometries[i]}
            position={[0, yPos, 0]}
            onClick={(e) => {
              e.stopPropagation();
              onSelectLayer?.(layer);
            }}
          >
            <meshPhysicalMaterial
              map={textures[i]}
              color={layer.color}
              roughness={isSelected ? 0.18 : 0.34}
              metalness={0.04}
              clearcoat={0.55}
              clearcoatRoughness={0.22}
              emissive={isSelected ? "#38bdf8" : isAffected ? layer.color : "#000000"}
              emissiveIntensity={isSelected ? 0.48 : isAffected ? 0.2 : 0.0}
              transparent
              opacity={selectedLayerId ? (isSelected ? 0.98 : 0.42) : isAffected ? 0.94 : 0.84}
            />
          </mesh>
        );
      })}

      {/* Pathology Overlay: DME / RVO Intraretinal Cystoid Fluid Pockets */}
      {hasDme &&
        cystPositions.map(([x, y, z, r], idx) => (
          <mesh key={`cyst-${idx}`} position={[x, y + explodeFactor * 0.12, z]}>
            <sphereGeometry args={[r, 24, 18]} />
            <meshPhysicalMaterial
              color="#38bdf8"
              emissive="#0284c7"
              emissiveIntensity={0.85}
              roughness={0.08}
              transparent
              opacity={0.78}
            />
          </mesh>
        ))}

      {/* Pathology Overlay: CNV Subretinal Neovascular Membrane + SRF Pocket */}
      {hasCnv && (
        <group position={[0, -0.34 - explodeFactor * 0.35, 0.22]}>
          <mesh scale={[1.6, 0.52, 0.95]}>
            <sphereGeometry args={[0.52, 32, 20]} />
            <meshStandardMaterial
              color="#fb7185"
              emissive="#e11d48"
              emissiveIntensity={1.15}
              roughness={0.35}
              transparent
              opacity={0.92}
            />
          </mesh>
          <mesh position={[0, 0.24, 0]} scale={[2.1, 0.42, 1.0]}>
            <sphereGeometry args={[0.52, 32, 20]} />
            <meshPhysicalMaterial
              color="#38bdf8"
              emissive="#0369a1"
              emissiveIntensity={0.45}
              roughness={0.1}
              transparent
              opacity={0.55}
            />
          </mesh>
        </group>
      )}

      {/* Pathology Overlay: CSR Smooth Serous Detachment */}
      {hasCsr && (
        <mesh position={[0, -0.26 - explodeFactor * 0.32, 0.12]} scale={[2.1, 0.52, 1.15]}>
          <sphereGeometry args={[0.5, 32, 20]} />
          <meshPhysicalMaterial
            color="#34d399"
            emissive="#059669"
            emissiveIntensity={0.7}
            roughness={0.08}
            transparent
            opacity={0.62}
          />
        </mesh>
      )}

      {/* Pathology Overlay: DRUSEN Golden Sub-RPE Mounds */}
      {hasDrusen && (
        <group position={[0, -0.52 - explodeFactor * 0.58, 0.25]}>
          {[
            [-1.1, 0.24],
            [-0.25, 0.18],
            [0.95, 0.22],
          ].map(([dx, rad], i) => (
            <mesh key={`druse-${i}`} position={[dx, 0, 0]} scale={[1.35, 0.65, 1.1]}>
              <sphereGeometry args={[rad, 24, 16]} />
              <meshStandardMaterial
                color="#f59e0b"
                emissive="#d97706"
                emissiveIntensity={0.95}
                roughness={0.3}
              />
            </mesh>
          ))}
        </group>
      )}

      {/* Pathology Overlay: ERM Taut Epiretinal Sheet */}
      {hasErm && (
        <mesh position={[0, 1.2 + explodeFactor * 1.12, 0]} rotation={[0, 0, 0]}>
          <boxGeometry args={[5.5, 0.035, 2.2]} />
          <meshStandardMaterial
            color="#2dd4bf"
            emissive="#14b8a6"
            emissiveIntensity={1.25}
            transparent
            opacity={0.78}
          />
        </mesh>
      )}
    </group>
  );
}

export function RetinalLayersScene(props: Props) {
  const [mounted, setMounted] = useState(false);
  const [webglOk, setWebglOk] = useState(true);

  useEffect(() => {
    setMounted(true);
    setWebglOk(canUseWebGL());
  }, []);

  const fallback = (
    <img
      src="/images/oct-normal.jpg"
      alt="Illustrative retinal OCT cross section"
      className="h-full w-full rounded-xl object-cover"
    />
  );

  if (!mounted || !webglOk) return fallback;

  return (
    <WebGLBoundary fallback={fallback}>
      <div className="h-full w-full" aria-label="Interactive 3D 10-layer retinal cross-section">
        <Canvas
          dpr={[1, 1.5]}
          camera={{ position: [0.4, 1.7, 7.6], fov: 38 }}
          gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        >
          <Environment resolution={128} frames={1}>
            <Lightformer form="rect" intensity={2.2} position={[3, 4, 4]} scale={[5, 3, 1]} color="#f8fafc" />
            <Lightformer form="circle" intensity={1.8} position={[-4, 1, 2]} scale={3} color="#38bdf8" />
            <Lightformer form="rect" intensity={1.2} position={[0, -3, 2]} scale={[6, 2, 1]} color="#fbbf24" />
          </Environment>
          <ambientLight intensity={0.48} />
          <directionalLight position={[5, 8, 6]} intensity={2.0} color="#f8fafc" />
          <directionalLight position={[-5, 2, -4]} intensity={1.1} color="#38bdf8" />
          <pointLight position={[0, -2, 3]} intensity={1.4} color="#f59e0b" distance={9} />
          <RetinalStack {...props} />
          <OrbitControls
            enableDamping
            dampingFactor={0.08}
            minDistance={4.2}
            maxDistance={12}
            maxPolarAngle={Math.PI * 0.62}
          />
        </Canvas>
      </div>
    </WebGLBoundary>
  );
}
