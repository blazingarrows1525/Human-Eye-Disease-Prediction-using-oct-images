import { runStage } from "@/components/webgl";
import data from "@/data/scans.json";
import type { Line } from "./buildLine";

interface LineOptions {
  canvas: HTMLCanvasElement;
  /** The step that the reader is at, with fractions on the way to the next one. */
  whereabouts: () => number;
  /** The share of the picture's width, from its left, that has nothing in front of it. */
  clear: () => number;
  /** Elements with `data-place`, to be kept at their places in the room. */
  words: HTMLElement;
  moves: boolean;
  onReady: () => void;
  onFail: () => void;
}

/** Follows the scan through the model as the page scrolls. Returns how to stop. */
export function startLine({ canvas, whereabouts, clear, words, moves, onReady, onFail }: LineOptions): () => void {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: true });
  if (!gl) {
    onFail();
    return () => {};
  }
  let line: Line | null = null;
  let places: typeof import("./buildLine").PLACES = {};
  let stopped = false;
  let shown = false;
  let at: number | null = null;
  const pointer = { x: 0, y: 0 };
  const sway = { x: 0, y: 0 };
  const labels = [...words.querySelectorAll<HTMLElement>("[data-place]")];

  async function load() {
    const { whole, heat, input, maps } = data.steps;
    const sources = { whole, heat, input, maps };
    const pictures = Object.fromEntries(
      Object.entries(sources).map(([name, src]) => {
        const picture = new Image();
        picture.src = src;
        return [name, picture];
      }),
    ) as Record<keyof typeof sources, HTMLImageElement>;
    const [scene] = await Promise.all([import("./buildLine"), ...Object.values(pictures).map((picture) => picture.decode())]);
    if (stopped || !gl) return;
    places = scene.PLACES;
    line = scene.buildLine(canvas, gl, pictures);
  }

  function onMove(event: PointerEvent) {
    if (event.pointerType === "touch") return;
    pointer.x = (2 * event.clientX) / window.innerWidth - 1;
    pointer.y = 1 - (2 * event.clientY) / window.innerHeight;
  }
  if (moves) window.addEventListener("pointermove", onMove, { passive: true });

  const stop = runStage({
    canvas,
    gl,
    load,
    draw(_, dt, aspect, isNew) {
      if (!line) return;
      const target = moves ? whereabouts() : Math.round(whereabouts());
      const follow = moves && at !== null ? 1 - Math.exp(-7 * dt) : 1;
      at = Math.abs(target - (at ?? target)) < 0.0005 ? target : (at ?? target) + (target - (at ?? target)) * follow;
      sway.x += (pointer.x - sway.x) * (1 - Math.exp(-4 * dt));
      sway.y += (pointer.y - sway.y) * (1 - Math.exp(-4 * dt));
      const wide = clear();
      if (!isNew(at, wide, Math.round(400 * sway.x), Math.round(400 * sway.y))) return;
      line.draw(at, aspect, wide, sway);

      const { clientWidth, clientHeight } = canvas;
      for (const label of labels) {
        const { at: spot, steps, above } = places[label.dataset.place ?? ""];
        const near = Math.min(...steps.map((step) => Math.abs(step - (at ?? 0))));
        // Between two of its steps a word stays.
        const between = at > steps[0] && at < steps[steps.length - 1];
        label.style.opacity = String(between ? 1 : Math.min(1, Math.max(0, 1.8 - 6 * near)));
        const { x, y } = line.project(spot);
        label.style.transform = `translate(${(x * clientWidth).toFixed(1)}px, ${(y * clientHeight).toFixed(1)}px) translate(-50%, ${above ? -100 : 0}%)`;
      }
      if (!shown) {
        shown = true;
        onReady();
      }
    },
    onFail,
  });

  return () => {
    stopped = true;
    stop();
    window.removeEventListener("pointermove", onMove);
    line?.dispose();
  };
}
