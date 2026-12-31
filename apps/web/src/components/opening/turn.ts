import { VIEWS, type Axis } from "./anatomy.ts";

/** Pixels per millimeter in the first and the last picture. The ones between are only seen in motion, and are coarser. */
const DENSITY = 40;

export interface Turn {
  axis: Axis;
  canvas: HTMLCanvasElement;
  /** Puts the eye on the canvas, turned this far, from 0 to 1. False as long as there is no picture yet. */
  show: (turned: number) => boolean;
  stop: () => void;
}

/** First and last picture first, then always the middle of the widest gap, so that every early stop looks right. */
export function spreadOut(count: number): number[] {
  const order = [0, count - 1];
  const gaps = [[0, count - 1]];
  while (gaps.length) {
    const [from, to] = gaps.shift()!;
    const middle = Math.floor((from + to) / 2);
    if (middle === from) continue;
    order.push(middle);
    gaps.push([from, middle], [middle, to]);
  }
  return order;
}

/** Loads the pictures of the turning eye once the page itself has finished, and draws whichever comes closest. */
export function loadTurn(axis: Axis, canvas: HTMLCanvasElement, onLoad: () => void): Turn {
  const places = VIEWS[axis].turn;
  const left = Math.min(...places.map(([x]) => x));
  const top = Math.min(...places.map(([, y]) => y));
  const width = Math.max(...places.map(([x, , w]) => x + w)) - left;
  const height = Math.max(...places.map(([, y, , h]) => y + h)) - top;
  Object.assign(canvas, { width: Math.ceil(width * DENSITY), height: Math.ceil(height * DENSITY) });
  Object.assign(canvas.style, { left: `calc(var(--mm) * ${left})`, top: `calc(var(--mm) * ${top})`, width: `calc(var(--mm) * ${width})`, height: `calc(var(--mm) * ${height})` });
  const pen = canvas.getContext("2d");
  const pictures: (HTMLImageElement | undefined)[] = [];
  let [stopped, shown] = [false, -1];

  async function load() {
    for (const i of spreadOut(places.length)) {
      if (stopped) return;
      const picture = new Image();
      picture.src = `/opening/eye/${axis}/turn-${String(i).padStart(2, "0")}.webp`;
      try {
        await picture.decode();
      } catch {
        continue;
      }
      pictures[i] = picture;
      shown = -1;
      onLoad();
    }
  }
  if (document.readyState === "complete") load();
  else window.addEventListener("load", load, { once: true });

  return {
    axis,
    canvas,
    show(turned) {
      const wanted = turned * (places.length - 1);
      let best = -1;
      pictures.forEach((_, i) => {
        if (best < 0 || Math.abs(i - wanted) < Math.abs(best - wanted)) best = i;
      });
      if (best < 0 || !pen) return false;
      if (best !== shown) {
        const [x, y, w, h] = places[best];
        pen.clearRect(0, 0, canvas.width, canvas.height);
        pen.drawImage(pictures[best]!, (x - left) * DENSITY, (y - top) * DENSITY, w * DENSITY, h * DENSITY);
        shown = best;
      }
      return true;
    },
    stop() {
      stopped = true;
      window.removeEventListener("load", load);
    },
  };
}
