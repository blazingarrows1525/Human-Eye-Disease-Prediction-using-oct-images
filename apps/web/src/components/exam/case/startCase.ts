import { runStage } from "@/components/webgl";
import type { buildCase } from "./buildCase";

interface CaseOptions {
  canvas: HTMLCanvasElement;
  /** Whether the case turns a little with the pointer. */
  moves: boolean;
  onHover: (index: number) => void;
  onPick: (index: number, touched: boolean) => void;
  onReady: () => void;
  onFail: () => void;
}

/** Shows the lens case. Returns how to hold up a lens, and how to stop. */
export function startCase({ canvas, moves, onHover, onPick, onReady, onFail }: CaseOptions) {
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: true });
  let lens: number | null = null;
  const hold = (index: number | null) => {
    lens = index;
  };
  if (!gl) {
    onFail();
    return { hold, stop: () => {} };
  }

  let scene: ReturnType<typeof buildCase> | null = null;
  let stopped = false;
  let shown = false;
  const look = { x: 0, y: 0 };

  async function load() {
    const iris = new Image();
    iris.src = "/eye/iris-1024.webp";
    const [{ buildCase }] = await Promise.all([import("./buildCase"), iris.decode()]);
    if (!stopped && gl) scene = buildCase(canvas, gl, iris);
  }

  const place = ({ clientX, clientY }: PointerEvent): [number, number] => {
    const box = canvas.getBoundingClientRect();
    return [(2 * (clientX - box.left)) / box.width - 1, 1 - (2 * (clientY - box.top)) / box.height];
  };
  function onMove(event: PointerEvent) {
    const [x, y] = place(event);
    if (moves) [look.x, look.y] = [x, y];
    if (event.pointerType === "touch") return;
    const found = scene?.at(x, y) ?? null;
    canvas.style.cursor = found === null ? "" : "pointer";
    if (found !== null && found !== lens) onHover(found);
  }
  function onClick(event: MouseEvent) {
    const found = scene?.at(...place(event as PointerEvent));
    if (found !== null && found !== undefined) onPick(found, (event as PointerEvent).pointerType === "touch");
  }
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("click", onClick);

  const stop = runStage({
    canvas,
    gl,
    load,
    draw(_, dt, aspect, isNew) {
      scene?.draw(dt, aspect, lens, look, isNew);
      if (scene && !shown) {
        shown = true;
        onReady();
      }
    },
    onFail,
  });

  return {
    hold,
    stop() {
      stopped = true;
      stop();
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("click", onClick);
      scene?.dispose();
    },
  };
}
