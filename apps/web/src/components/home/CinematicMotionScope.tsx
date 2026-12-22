"use client";

import { useEffect, useRef } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

/**
 * Attaches refined, restrained cinematic choreography to descendants:
 * - [data-cine-reveal]: smooth fade + vertical glide on viewport entry (once)
 * - [data-cine-clip]: architectural vertical clip-path image curtain reveal
 * - [data-cine-parallax]: subtle continuous scroll parallax inside overflow-hidden frame
 */
export function CinematicMotionScope({ children }: { children: React.ReactNode }) {
  const scopeRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = scopeRef.current;
    if (!root) return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduceMotion) return;

    const ctx = gsap.context(() => {
      // Hero instant intro sequence (text always readable even before completion)
      const heroItems = root.querySelectorAll("[data-hero-stagger]");
      if (heroItems.length > 0) {
        gsap.fromTo(
          heroItems,
          { y: 22, opacity: 0.001 },
          {
            y: 0,
            opacity: 1,
            duration: 0.85,
            ease: "power4.out",
            stagger: 0.08,
            clearProps: "transform",
          },
        );
      }

      // Section reveals
      gsap.utils.toArray<HTMLElement>("[data-cine-reveal]", root).forEach((el) => {
        gsap.fromTo(
          el,
          { y: 30, opacity: 0 },
          {
            y: 0,
            opacity: 1,
            duration: 0.9,
            ease: "power3.out",
            clearProps: "transform",
            scrollTrigger: {
              trigger: el,
              start: "top 84%",
              once: true,
            },
          },
        );
      });

      // Architectural photo curtain reveals
      gsap.utils.toArray<HTMLElement>("[data-cine-clip]", root).forEach((fig) => {
        const img = fig.querySelector("img");
        const tl = gsap.timeline({
          scrollTrigger: { trigger: fig, start: "top 82%", once: true },
        });
        tl.fromTo(
          fig,
          { clipPath: "inset(8% 0% 8% 0% round 16px)" },
          { clipPath: "inset(0% 0% 0% 0% round 16px)", duration: 1.05, ease: "power4.out" },
        );
        if (img) {
          tl.fromTo(img, { scale: 1.08 }, { scale: 1, duration: 1.2, ease: "power4.out" }, 0);
        }
      });

      // Gentle background parallax
      gsap.utils.toArray<HTMLElement>("[data-cine-parallax]", root).forEach((el) => {
        const speed = Number(el.dataset.cineParallax || 14);
        gsap.to(el, {
          yPercent: -speed,
          ease: "none",
          scrollTrigger: {
            trigger: el.parentElement ?? el,
            start: "top bottom",
            end: "bottom top",
            scrub: 0.9,
          },
        });
      });
    }, root);

    return () => ctx.revert();
  }, []);

  return <div ref={scopeRef}>{children}</div>;
}
