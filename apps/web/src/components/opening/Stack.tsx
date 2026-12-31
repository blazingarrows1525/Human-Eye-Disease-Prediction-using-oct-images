import type { Ref } from "react";
import { COLUMN, FAR, OPEN, project, RETINA, SCAN, type Pose } from "./camera";

/** The pictures are laid out this much larger than they first appear, so that they stay sharp when the camera comes close. */
export const SPARE = 2;

type Parts = Pick<Pose, "tilt" | "iris" | "scan" | "float">;
const radii = (n: number) => `calc(var(--radius) * ${(SPARE * n).toFixed(4)})`;

/** How each part sits at one moment. Used for every frame of the scroll and for the still version. */
export function arrange({ tilt, iris, scan, float }: Parts) {
  return {
    turn: `rotateX(${tilt.toFixed(3)}deg)`,
    iris: `translateZ(${radii(iris)})`,
    float: `rotateX(-90deg) translateY(${radii(-float)})`,
    scan: `translateY(${(100 * (1 - scan)).toFixed(2)}%)`,
    /** As long as the iris lies on it, nobody can see the retina. */
    hidden: iris === 0,
  };
}

export interface StackRefs {
  turn?: Ref<HTMLDivElement>;
  retina?: Ref<HTMLImageElement>;
  float?: Ref<HTMLDivElement>;
  scan?: Ref<HTMLImageElement>;
  iris?: Ref<HTMLImageElement>;
}

interface StackProps {
  parts: Parts;
  refs?: StackRefs;
  /** How large the iris gets on screen, for picking a file. */
  sizes: string;
  first?: boolean;
}

/** The eye from the front: iris, a scan standing in the retina, and the retina. All three are photographs. */
export function Stack({ parts, refs = {}, sizes, first }: StackProps) {
  const at = arrange(parts);
  const disc = (size: number) => ({ width: radii(2 * size), height: radii(2 * size), left: radii(-size), top: radii(-size) });
  return (
    <div className="absolute" style={{ perspective: radii(FAR), perspectiveOrigin: "0 0" }}>
      <div ref={refs.turn} className="transform-3d" style={{ transform: at.turn }}>
        <img
          ref={refs.retina}
          src="/opening/retina.webp"
          alt=""
          width={1386}
          height={1386}
          className="absolute max-w-none"
          style={{ ...disc(RETINA), visibility: at.hidden ? "hidden" : "visible" }}
        />
        <div
          ref={refs.float}
          className="absolute origin-bottom overflow-hidden"
          style={{ width: radii(SCAN.width), height: radii(SCAN.height), left: radii(-SCAN.width / 2), top: radii(-SCAN.height), transform: at.float }}
        >
          <img ref={refs.scan} src="/opening/scan.webp" alt="" width={1536} height={380} className="h-full w-full max-w-none" style={{ transform: at.scan }} />
        </div>
        <img
          ref={refs.iris}
          src="/opening/iris-1200.webp"
          srcSet="/opening/iris-1200.webp 1200w, /opening/iris-2048.webp 2048w"
          sizes={sizes}
          alt=""
          width={2048}
          height={2048}
          fetchPriority={first ? "high" : undefined}
          loading={first ? undefined : "lazy"}
          className="absolute max-w-none"
          style={{ ...disc(1), transform: at.iris }}
        />
      </div>
    </div>
  );
}

const side = (x: number, up: number) => project(x, 0, up, OPEN.tilt);
/** From the top down. Each name points at the right-hand edge of its part. */
export const NAMES = [
  { part: "iris", name: "Iris", at: side(1, OPEN.iris) },
  { part: "scan", name: "OCT scan", at: side(SCAN.width / 2, OPEN.float + 0.6 * SCAN.height) },
  { part: "retina", name: "Retina", at: side(RETINA, 0) },
] as const;
interface NameProps {
  name: string;
  at: readonly [number, number];
  ref?: Ref<HTMLParagraphElement>;
}

/** A thin line from a part to its name. Positions count from the middle of the retina, in radii. */
export function Name({ name, at: [x, y], ref }: NameProps) {
  return (
    <p ref={ref} className="absolute flex h-0 items-center gap-2 font-bold whitespace-nowrap" style={{ left: `calc(var(--radius) * ${x.toFixed(4)})`, top: `calc(var(--radius) * ${y.toFixed(4)})` }}>
      <span aria-hidden="true" className="ml-1.5 h-px origin-left scale-x-(--drawn,1) bg-current" style={{ width: `calc(var(--radius) * ${(COLUMN - x).toFixed(4)} + var(--lead))` }} />
      {name}
    </p>
  );
}
