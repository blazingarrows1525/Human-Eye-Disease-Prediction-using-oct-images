"use client";

import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

const CHAPTERS = [
  {
    id: "01",
    depth: "0.0 mm",
    eyebrow: "Anterior Surface · Tear Film",
    title: "70% of optical power begins at a 550 µm dome.",
    body: "A uniform corneal tear meniscus focuses incoming 840 nm imaging light before it reaches the pupil. Slit-lamp reflections immediately expose surface irregularity or drying.",
    image: "/images/eye-slit-lamp-macro.jpg",
    alt: "Macro side-profile photograph of a real human eye catching a horizontal cyan slit-lamp beam",
    accent: "#38bdf8",
  },
  {
    id: "02",
    depth: "3.2–18.0 mm",
    eyebrow: "Refractive Axis · Lens & Vitreous",
    title: "Coherent light traverses clear media without contact.",
    body: "The biconvex lens suspended by zonule fibers directs a near-infrared beam cleanly through the transparent vitreous cavity to resolve the foveal center 24 mm deep.",
    image: "/images/hero-eye-cutaway-xray.jpg",
    alt: "Photorealistic anatomical sagittal cross-section of a human eye showing lens, zonules, vitreous, and optical beam",
    accent: "#2dd4bf",
  },
  {
    id: "03",
    depth: "24.0 mm",
    eyebrow: "Microscopic Retina · Sub-RPE Space",
    title: "Tiny golden drusen lift photoreceptors years before blur.",
    body: "Between Bruch's membrane and the retinal pigment epithelium, lipid-protein deposits gently arch the ellipsoid zone—silent to patients until advanced AMD develops.",
    image: "/images/hero-retina-close.jpg",
    alt: "Microscopic photorealistic render of a human macular retina slab showing rods, cones, choroid, and golden drusen",
    accent: "#f59e0b",
  },
  {
    id: "04",
    depth: "SD-OCT",
    eyebrow: "Clinical Synthesis · 2-Second Scan",
    title: "Every B-scan becomes an auditable, calibrated readout.",
    body: "Retinal-band ROI cropping strips black vitreous margins and scanner borders so ConvNeXt-Small inspects full horizontal drusen geometry and overlays live activation maps.",
    image: "/images/spatial-consultation.jpg",
    alt: "Clinician holding a backlit translucent glass plate displaying a retinal OCT cross-section",
    accent: "#38bdf8",
  },
];

export function OpticalDiveSequence() {
  const sectionRef = useRef<HTMLElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [activeIdx, setActiveIdx] = useState(0);
  const manualLockRef = useRef(false);
  const [progress, setProgress] = useState(0);
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const isReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    setReduced(isReduced);
    if (isReduced || !sectionRef.current || !stageRef.current) return;

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: sectionRef.current,
        start: "top top",
        end: () => `+=${window.innerHeight * 2.6}`,
        pin: stageRef.current,
        scrub: 0.6,
        invalidateOnRefresh: true,
        onUpdate: (self) => {
          setProgress(self.progress);
          if (!manualLockRef.current) {
            const idx = Math.min(CHAPTERS.length - 1, Math.floor(self.progress * CHAPTERS.length));
            setActiveIdx(idx);
          }
        },
      });
    }, sectionRef);

    return () => ctx.revert();
  }, []);

  if (reduced) {
    return (
      <section className="border-t border-white/10 bg-[#020408] py-24">
        <div className="mx-auto max-w-7xl space-y-16 px-6 sm:px-10">
          {CHAPTERS.map((ch) => (
            <div key={ch.id} className="grid items-center gap-10 lg:grid-cols-12">
              <div className="bezel-outer lg:col-span-7">
                <img
                  src={ch.image}
                  alt={ch.alt}
                  className="bezel-inner aspect-[16/9] w-full object-cover"
                />
              </div>
              <div className="space-y-4 lg:col-span-5">
                <p className="font-mono text-[11px] uppercase tracking-[0.2em]" style={{ color: ch.accent }}>
                  {ch.id} · {ch.depth} · {ch.eyebrow}
                </p>
                <h2 className="font-[family-name:var(--font-display)] text-3xl font-medium tracking-tight text-white">
                  {ch.title}
                </h2>
                <p className="text-sm leading-relaxed text-slate-400">{ch.body}</p>
              </div>
            </div>
          ))}
        </div>
      </section>
    );
  }

  return (
    <section ref={sectionRef} className="relative border-t border-white/10 bg-[#020408]">
      <div
        ref={stageRef}
        className="relative flex min-h-[100dvh] w-full items-center overflow-hidden bg-[#020408]"
      >
        {/* Cross-fading full-bleed photographic plates driven strictly by scroll progress */}
        {CHAPTERS.map((ch, i) => {
          const isActive = i === activeIdx;
          const localScale = isActive ? 1.0 + (progress * CHAPTERS.length - i) * 0.06 : 1.08;
          return (
            <div
              key={ch.id}
              aria-hidden={!isActive}
              className={`absolute inset-0 transition-opacity duration-700 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                isActive ? "opacity-100" : "opacity-0"
              }`}
            >
              <img
                src={ch.image}
                alt={ch.alt}
                className="h-full w-full object-cover object-center transition-transform duration-300 ease-out"
                style={{ transform: `scale(${Math.max(1, Math.min(1.09, localScale)).toFixed(3)})` }}
              />
              <div className="absolute inset-0 bg-[linear-gradient(90deg,rgba(2,4,8,0.92)_0%,rgba(2,4,8,0.68)_38%,rgba(2,4,8,0.18)_75%,rgba(2,4,8,0.45)_100%)]" />
              <div className="absolute inset-0 bg-[linear-gradient(180deg,rgba(2,4,8,0.65)_0%,transparent_22%,transparent_78%,rgba(2,4,8,0.88)_100%)]" />
            </div>
          );
        })}

        {/* Floating Typographic Story Layer */}
        <div className="relative z-10 mx-auto grid w-full max-w-7xl items-center gap-12 px-6 py-24 sm:px-10 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-6">
            <div className="flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.22em] text-slate-400">
              <span style={{ color: CHAPTERS[activeIdx].accent }}>
                DEPTH {CHAPTERS[activeIdx].depth}
              </span>
              <span className="h-px w-8 bg-white/20" />
              <span>{CHAPTERS[activeIdx].eyebrow}</span>
            </div>

            <div className="relative min-h-[190px] sm:min-h-[210px]">
              {CHAPTERS.map((ch, i) => (
                <div
                  key={ch.id}
                  className={`transition-all duration-700 ease-[cubic-bezier(0.32,0.72,0,1)] ${
                    i === activeIdx
                      ? "relative translate-y-0 opacity-100"
                      : "pointer-events-none absolute inset-x-0 top-0 translate-y-6 opacity-0"
                  }`}
                >
                  <h2 className="font-[family-name:var(--font-display)] text-3xl font-medium leading-[1.06] tracking-[-0.025em] text-white sm:text-5xl">
                    {ch.title}
                  </h2>
                  <p className="mt-5 max-w-lg text-base leading-relaxed text-slate-300">
                    {ch.body}
                  </p>
                </div>
              ))}
            </div>

            {/* Chapter Jump Dots */}
            <div className="flex flex-wrap gap-2 pt-2">
              {CHAPTERS.map((ch, i) => (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => {
                    manualLockRef.current = true;
                    setActiveIdx(i);
                    setProgress((i + 0.5) / CHAPTERS.length);
                  }}
                  className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 font-mono text-[10px] uppercase tracking-wider transition-all duration-300 ${
                    i === activeIdx
                      ? "border-white/35 bg-white/12 text-white"
                      : "border-white/10 bg-black/30 text-slate-400 hover:border-white/25 hover:text-slate-200"
                  }`}
                >
                  <span style={{ color: i === activeIdx ? ch.accent : undefined }}>{ch.id}</span>
                  <span>{ch.depth}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Minimal Vertical Axial Depth Gauge */}
          <div className="hidden justify-end lg:col-span-6 lg:flex">
            <div className="flex items-center gap-4">
              <div className="flex flex-col items-end gap-1 font-mono text-[10px] uppercase tracking-widest text-slate-400">
                <span>Axial Optical Axis</span>
                <span className="tabular-nums text-white">{CHAPTERS[activeIdx].depth}</span>
              </div>
              <div className="relative h-64 w-1 overflow-hidden rounded-full bg-white/12">
                <div
                  className="absolute inset-x-0 top-0 rounded-full bg-gradient-to-b from-sky-400 via-teal-400 to-amber-400 transition-all duration-150"
                  style={{ height: `${Math.max(8, Math.round(progress * 100))}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
