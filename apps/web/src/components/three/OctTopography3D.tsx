"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { canUseWebGL, WebGLBoundary } from "./WebGLBoundary";

export type TopographyPalette = "optical" | "grayscale" | "thermal";

interface Props {
  imageUrl: string;
  elevation: number;
  palette: TopographyPalette;
  wireframe: boolean;
  scanEnabled: boolean;
}

const TOPO_VERT = /* glsl */ `
  uniform sampler2D uHeightMap;
  uniform float uElevation;
  varying vec2 vUv;
  varying float vHeight;

  void main() {
    vUv = uv;
    float lum = texture2D(uHeightMap, uv).r;
    vHeight = lum;
    vec3 displaced = position;
    displaced.z += lum * uElevation;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
  }
`;

const TOPO_FRAG = /* glsl */ `
  uniform float uTime;
  uniform int uPalette;
  uniform float uScanEnabled;
  varying vec2 vUv;
  varying float vHeight;

  void main() {
    vec3 col;
    if (uPalette == 1) {
      col = vec3(vHeight);
    } else if (uPalette == 2) {
      vec3 low = vec3(0.03, 0.09, 0.16);
      vec3 mid = vec3(0.08, 0.72, 0.65);
      vec3 warm = vec3(0.96, 0.62, 0.04);
      vec3 high = vec3(0.98, 0.44, 0.52);
      col = vHeight < 0.35
        ? mix(low, mid, vHeight / 0.35)
        : vHeight < 0.7
          ? mix(mid, warm, (vHeight - 0.35) / 0.35)
          : mix(warm, high, (vHeight - 0.7) / 0.3);
    } else {
      vec3 deep = vec3(0.03, 0.06, 0.12);
      vec3 cyan = vec3(0.22, 0.74, 0.97);
      vec3 amber = vec3(0.96, 0.62, 0.04);
      col = mix(deep, cyan, smoothstep(0.08, 0.62, vHeight));
      col = mix(col, amber, smoothstep(0.66, 0.96, vHeight));
    }

    float contour = abs(fract(vHeight * 14.0) - 0.5);
    float contourLine = smoothstep(0.05, 0.0, contour) * 0.22;
    col += vec3(0.75, 0.95, 1.0) * contourLine;

    float scanPos = fract(uTime * 0.16);
    float scanBeam = smoothstep(0.025, 0.0, abs(vUv.x - scanPos)) * uScanEnabled;
    col += vec3(0.22, 0.85, 1.0) * scanBeam * 0.85;

    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function HeightMesh({ imageUrl, elevation, palette, wireframe, scanEnabled }: Props) {
  const matRef = useRef<THREE.ShaderMaterial | null>(null);
  const [texture, setTexture] = useState<THREE.Texture | null>(null);

  useEffect(() => {
    let active = true;
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!active) return;
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 144;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, 256, 144);
      const tex = new THREE.CanvasTexture(canvas);
      tex.needsUpdate = true;
      setTexture((prev) => {
        prev?.dispose();
        return tex;
      });
    };
    img.src = imageUrl;
    return () => {
      active = false;
    };
  }, [imageUrl]);

  const material = useMemo(() => {
    return new THREE.ShaderMaterial({
      uniforms: {
        uHeightMap: { value: null },
        uElevation: { value: elevation },
        uTime: { value: 0 },
        uPalette: { value: palette === "grayscale" ? 1 : palette === "thermal" ? 2 : 0 },
        uScanEnabled: { value: scanEnabled ? 1.0 : 0.0 },
      },
      vertexShader: TOPO_VERT,
      fragmentShader: TOPO_FRAG,
      wireframe,
      side: THREE.DoubleSide,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    matRef.current = material;
    return () => {
      material.dispose();
    };
  }, [material]);

  useEffect(() => {
    if (texture) {
      material.uniforms.uHeightMap.value = texture;
    }
    material.uniforms.uElevation.value = elevation;
    material.uniforms.uPalette.value = palette === "grayscale" ? 1 : palette === "thermal" ? 2 : 0;
    material.uniforms.uScanEnabled.value = scanEnabled ? 1.0 : 0.0;
    material.wireframe = wireframe;
  }, [material, texture, elevation, palette, scanEnabled, wireframe]);

  useFrame((state) => {
    if (matRef.current) {
      matRef.current.uniforms.uTime.value = state.clock.elapsedTime;
    }
  });

  if (!texture) return null;

  return (
    <mesh rotation={[-Math.PI * 0.38, 0, 0]} position={[0, -0.25, 0]} material={material}>
      <planeGeometry args={[6.4, 3.6, 160, 90]} />
    </mesh>
  );
}

export function OctTopography3D(props: Props) {
  const [mounted, setMounted] = useState(false);
  const [webglOk, setWebglOk] = useState(true);

  useEffect(() => {
    setMounted(true);
    setWebglOk(canUseWebGL());
  }, []);

  const fallback = (
    <img
      src={props.imageUrl}
      alt="OCT retinal B-scan preview"
      className="h-full w-full object-contain"
    />
  );

  if (!mounted || !webglOk) return fallback;

  return (
    <WebGLBoundary fallback={fallback}>
      <div className="h-full w-full" aria-label="Interactive 3D OCT retinal luminance topography mesh">
        <Canvas
          dpr={[1, 1.5]}
          camera={{ position: [0, 3.2, 5.2], fov: 44 }}
          gl={{ antialias: true, powerPreference: "high-performance" }}
        >
          <color attach="background" args={["#060a14"]} />
          <HeightMesh {...props} />
          <OrbitControls enableDamping dampingFactor={0.08} minDistance={2.8} maxDistance={10} />
        </Canvas>
      </div>
    </WebGLBoundary>
  );
}
