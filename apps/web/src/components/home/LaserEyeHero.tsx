"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { ArrowUpRight, Pause, Play, ScanLine } from "lucide-react";
import { Suspense } from "react";
import { canUseWebGL, WebGLBoundary } from "@/components/three/WebGLBoundary";

const VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// Real-time GLSL dual-layer optical reveal shader:
// Sweeps a razor-sharp 840nm cyan coherence laser plane slicing the living macro human eye
// into its photorealistic sagittal anatomical cross-section with parallax depth & rim refraction.
const FRAG = /* glsl */ `
  uniform sampler2D uRealEye;
  uniform sampler2D uCutawayEye;
  uniform float uSplit;      // 0..1 reveal position across full viewport
  uniform float uTime;
  uniform vec2 uPointer;     // -1..1
  uniform vec2 uResolution;
  uniform vec2 uImgSize;
  varying vec2 vUv;

  vec2 coverUv(vec2 uv, vec2 viewRes, vec2 imgRes) {
    float viewAspect = viewRes.x / max(1.0, viewRes.y);
    float imgAspect = imgRes.x / max(1.0, imgRes.y);
    vec2 s = viewAspect > imgAspect
      ? vec2(1.0, imgAspect / viewAspect)
      : vec2(viewAspect / imgAspect, 1.0);
    return (uv - 0.5) * s + 0.5;
  }

  void main() {
    vec2 baseUv = coverUv(vUv, uResolution, uImgSize);

    // Subtle living depth parallax & micro-refraction near the laser slit
    float edgeDist = vUv.x - uSplit;
    float slitWarp = exp(-edgeDist * edgeDist * 180.0) * 0.012;
    vec2 eyeParallax = uPointer * 0.016;
    vec2 innerParallax = uPointer * 0.028;

    vec2 uvReal = clamp(baseUv - eyeParallax + vec2(slitWarp, 0.0), 0.002, 0.998);
    vec2 uvCut = clamp(baseUv - innerParallax - vec2(slitWarp * 0.65, 0.0), 0.002, 0.998);

    // Mild chromatic optical dispersion inside the narrow laser cut shoulder
    float disp = slitWarp * 0.28;
    vec3 realCol = vec3(
      texture2D(uRealEye, clamp(uvReal + vec2(disp, 0.0), 0.002, 0.998)).r,
      texture2D(uRealEye, uvReal).g,
      texture2D(uRealEye, clamp(uvReal - vec2(disp, 0.0), 0.002, 0.998)).b
    );
    vec3 cutCol = vec3(
      texture2D(uCutawayEye, clamp(uvCut + vec2(disp, 0.0), 0.002, 0.998)).r,
      texture2D(uCutawayEye, uvCut).g,
      texture2D(uCutawayEye, clamp(uvCut - vec2(disp, 0.0), 0.002, 0.998)).b
    );

    // Smooth anatomical cross-section slice mask (left = living eye, right = revealed cutaway)
    float mask = smoothstep(uSplit - 0.008, uSplit + 0.008, vUv.x);
    vec3 col = mix(realCol, cutCol, mask);

    // Delicate 840nm cyan-white optical slit beam with subtle shimmer
    float core = exp(-edgeDist * edgeDist * 32000.0);
    float halo = exp(-edgeDist * edgeDist * 650.0) * 0.34;
    float scanShimmer = 0.88 + 0.12 * sin(vUv.y * 18.0 - uTime * 2.2);
    vec3 laserCol = mix(vec3(0.08, 0.65, 0.96), vec3(0.86, 0.98, 1.0), core);
    col += laserCol * (core * 0.92 + halo) * scanShimmer;

    // Gentle left-side obsidian gradient so headline copy always maintains ultra-crisp contrast
    float leftFade = smoothstep(0.0, 0.44, vUv.x);
    col *= mix(0.18, 1.0, leftFade);

    // Subtle bottom vignette easing into the next darkroom section
    float botFade = smoothstep(0.0, 0.22, vUv.y);
    col *= mix(0.12, 1.0, botFade);

    // Whisper of corneal ambient specular breath following cursor
    vec2 specDelta = vUv - (vec2(0.68, 0.52) + uPointer * 0.08);
    float sheen = exp(-dot(specDelta, specDelta) * 14.0) * 0.06;
    col += vec3(0.55, 0.85, 1.0) * sheen;

    gl_FragColor = vec4(col, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function LaserPlane({
  splitRef,
  pointerRef,
}: {
  splitRef: React.MutableRefObject<number>;
  pointerRef: React.MutableRefObject<[number, number]>;
}) {
  const { size, viewport } = useThree();
  const [realTex, cutTex] = useLoader(THREE.TextureLoader, [
    "/images/hero-eye-realistic.jpg",
    "/images/hero-eye-cutaway-xray.jpg",
  ]);

  useEffect(() => {
    realTex.colorSpace = THREE.SRGBColorSpace;
    cutTex.colorSpace = THREE.SRGBColorSpace;
    realTex.minFilter = THREE.LinearFilter;
    cutTex.minFilter = THREE.LinearFilter;
  }, [realTex, cutTex]);

  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          uRealEye: { value: realTex },
          uCutawayEye: { value: cutTex },
          uSplit: { value: 0.62 },
          uTime: { value: 0 },
          uPointer: { value: new THREE.Vector2(0, 0) },
          uResolution: { value: new THREE.Vector2(size.width, size.height) },
          uImgSize: { value: new THREE.Vector2(1344, 756) },
        },
        vertexShader: VERT,
        fragmentShader: FRAG,
        depthWrite: false,
      }),
    [realTex, cutTex], // eslint-disable-line react-hooks/exhaustive-deps
  );

  useEffect(() => {
    return () => {
      mat.dispose();
    };
  }, [mat]);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    mat.uniforms.uTime.value = state.clock.elapsedTime;
    mat.uniforms.uResolution.value.set(size.width, size.height);
    mat.uniforms.uSplit.value = THREE.MathUtils.lerp(mat.uniforms.uSplit.value, splitRef.current, dt * 6.5);
    mat.uniforms.uPointer.value.x = THREE.MathUtils.lerp(mat.uniforms.uPointer.value.x, pointerRef.current[0], dt * 4.0);
    mat.uniforms.uPointer.value.y = THREE.MathUtils.lerp(mat.uniforms.uPointer.value.y, pointerRef.current[1], dt * 4.0);
  });

  return (
    <mesh scale={[viewport.width, viewport.height, 1]} material={mat}>
      <planeGeometry args={[1, 1]} />
    </mesh>
  );
}

export function LaserEyeHero() {
  const sectionRef = useRef<HTMLElement>(null);
  const [mounted, setMounted] = useState(false);
  const [webglOk, setWebglOk] = useState(true);
  const [inView, setInView] = useState(true);
  const [autoSweep, setAutoSweep] = useState(true);
  const [displaySplit, setDisplaySplit] = useState(66);
  const splitRef = useRef(0.66);
  const pointerRef = useRef<[number, number]>([0, 0]);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => setInView(entries[0]?.isIntersecting ?? true),
      { threshold: 0.02 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    setMounted(true);
    setWebglOk(canUseWebGL());
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setAutoSweep(false);
      splitRef.current = 0.64;
      setDisplaySplit(64);
    }
  }, []);

  // Gentle autonomous coherence beam sweep across the eye when idle
  useEffect(() => {
    if (!autoSweep) return;
    let start = performance.now();
    const tick = (now: number) => {
      const t = (now - start) * 0.00055;
      const v = 0.64 + Math.sin(t) * 0.19; // sweeps gracefully across cornea <-> macula
      splitRef.current = v;
      setDisplaySplit(Math.round(v * 100));
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [autoSweep]);

  function handlePointerMove(e: React.PointerEvent<HTMLElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    pointerRef.current = [nx * 2 - 1, -(ny * 2 - 1)];
    if (e.buttons === 1 || !autoSweep) {
      const clamped = Math.max(0.36, Math.min(0.92, nx));
      splitRef.current = clamped;
      setDisplaySplit(Math.round(clamped * 100));
    }
  }

  return (
    <section
      ref={sectionRef}
      onPointerMove={handlePointerMove}
      onPointerDown={(e) => {
        setAutoSweep(false);
        const rect = e.currentTarget.getBoundingClientRect();
        const clamped = Math.max(0.36, Math.min(0.92, (e.clientX - rect.left) / Math.max(1, rect.width)));
        splitRef.current = clamped;
        setDisplaySplit(Math.round(clamped * 100));
      }}
      className="relative flex min-h-[100dvh] flex-col justify-between overflow-hidden bg-[#020408] select-none"
    >
      {/* Full-bleed static poster fallback for instant first paint / no-JS / reduced motion */}
      <img
        src="/images/hero-eye-realistic.jpg"
        alt="Macro photograph of a living human eye crossed by a cyan optical coherence slit beam"
        className="absolute inset-0 h-full w-full object-cover object-[66%_center] opacity-95"
      />

      {/* Live WebGL Dual-Layer Optical Cross-Section Shader Canvas */}
      {mounted && webglOk && (
        <WebGLBoundary fallback={null}>
          <div className="pointer-events-none absolute inset-0" aria-hidden="true">
            <Canvas
              dpr={[1, 2]}
              frameloop={inView ? "always" : "never"}
              orthographic
              camera={{ zoom: 1, position: [0, 0, 1] }}
              gl={{
                antialias: true,
                alpha: false,
                toneMapping: THREE.ACESFilmicToneMapping,
                toneMappingExposure: 1.06,
                powerPreference: "high-performance",
              }}
            >
              <Suspense fallback={null}>
                <LaserPlane splitRef={splitRef} pointerRef={pointerRef} />
              </Suspense>
            </Canvas>
          </div>
        </WebGLBoundary>
      )}

      {/* Subtle atmospheric scrim ensuring crisp legibility on both mobile and desktop */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[#020408]/58 sm:bg-transparent sm:bg-[linear-gradient(90deg,rgba(2,4,8,0.92)_0%,rgba(2,4,8,0.62)_34%,rgba(2,4,8,0.08)_64%,rgba(2,4,8,0.22)_100%)]"
      />

      {/* Main Keynote Typography anchored in left obsidian negative space */}
      <div className="relative z-10 mx-auto flex w-full max-w-7xl flex-1 items-center px-6 pt-28 pb-16 sm:px-10">
        <div className="max-w-xl space-y-7">
          <div
            data-hero-stagger
            className="inline-flex items-center gap-2 rounded-full border border-white/12 bg-white/[0.04] px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-[0.2em] text-sky-300 backdrop-blur-md"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-teal-400" />
            Spatial Retinal OCT · v3.0
          </div>

          <h1
            data-hero-stagger
            className="font-[family-name:var(--font-display)] text-5xl font-medium leading-[0.98] tracking-[-0.03em] text-white sm:text-6xl lg:text-[74px]"
          >
            Every micron
            <span className="block text-slate-400">of sight,</span>
            <span className="block">revealed.</span>
          </h1>

          <p
            data-hero-stagger
            className="max-w-md text-[15px] leading-relaxed text-slate-300/95 sm:text-base"
          >
            Slice across a living human eye to explore its anatomical optics, experience how
            macular disease bends daily vision, and inspect real SD-OCT scans with calibrated AI
            and live Class Activation Maps.
          </p>

          {/* Button-in-Button Nested Pill CTAs */}
          <div data-hero-stagger className="flex flex-wrap items-center gap-4 pt-2">
            <Link
              href="/studio"
              className="group inline-flex h-13 items-center gap-4 rounded-full bg-white py-1.5 pr-1.5 pl-6 text-sm font-semibold text-[#020408] transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] hover:scale-[1.02] active:scale-[0.98]"
            >
              <span>Launch Studio</span>
              <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[#020408] text-white transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:scale-105">
                <ArrowUpRight className="h-4 w-4" />
              </span>
            </Link>
            <Link
              href="/atlas"
              className="inline-flex h-13 items-center rounded-full border border-white/25 bg-[#020408]/55 px-6 text-sm font-medium text-white backdrop-blur-md transition-colors duration-300 hover:border-white/45 hover:bg-white/[0.12]"
            >
              Disease Atlas
            </Link>
          </div>
        </div>
      </div>

      {/* Minimal Bottom Optical Slice Scrubber Rail */}
      <div className="relative z-10 border-t border-white/10 bg-[#020408]/65 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-6 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-10">
          <div className="flex flex-1 items-center gap-4">
            <button
              type="button"
              onClick={() => setAutoSweep((s) => !s)}
              aria-label={autoSweep ? "Pause laser cutaway sweep" : "Play laser cutaway sweep"}
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-white/15 bg-white/[0.05] text-sky-300 transition-colors hover:border-sky-400 hover:text-white"
            >
              {autoSweep ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </button>
            <ScanLine className="hidden h-4 w-4 text-sky-400 sm:block" />
            <span className="hidden font-mono text-[10px] uppercase tracking-[0.2em] text-slate-400 md:inline">
              Optical Slice
            </span>
            <input
              type="range"
              min={36}
              max={92}
              value={displaySplit}
              onChange={(e) => {
                setAutoSweep(false);
                const val = Number(e.target.value);
                setDisplaySplit(val);
                splitRef.current = val / 100;
              }}
              aria-label="Drag to slice between living human eye and anatomical cutaway"
              className="h-1 flex-1 max-w-xs cursor-pointer appearance-none rounded-full bg-white/15 accent-sky-400"
            />
            <span className="font-mono text-[11px] tabular-nums text-sky-300">{displaySplit}%</span>
          </div>

          <div className="flex flex-wrap items-center gap-6 font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400">
            <span>840 nm SD-OCT</span>
            <span>96.78% Test · n=4,227</span>
            <span className="text-teal-300">97.38% Drusen Recall</span>
          </div>
        </div>
      </div>
    </section>
  );
}
