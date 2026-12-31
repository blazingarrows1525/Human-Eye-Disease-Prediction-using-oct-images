import type { Ref } from "react";
import { GAPS, NAMES, opened, PARTS, row, VIEWS, type Axis, type Name, type Part } from "./anatomy";
import type { Place } from "./places";

/** Lengths on the page follow one size, so that the eye and its names always fit together. */
export const mm = (n: number) => `calc(var(--mm) * ${n.toFixed(3)})`;
const box = ([x, y, width, height]: Place) => ({ left: mm(x), top: mm(y), width: mm(width), height: mm(height) });

/** How far a part has moved when the eye is open by this much. */
export function shift(axis: Axis, part: Part, apart: number): string {
  const { away } = VIEWS[axis];
  return `translate(${mm(GAPS[part] * away[0] * apart)}, ${mm(GAPS[part] * away[1] * apart)})`;
}

/** These bowls hang one behind the other, and each throws its shadow on the next. */
const SHADES: Part[] = ["choroid", "pigment", "retina"];
/** Roughly how large a millimeter gets, for picking a file. */
const MILLIMETER = { wide: "1.9vh", tall: "2.7vw" };

interface LayersProps {
  axis: Axis;
  apart: number;
  onPart?: (part: Part) => Ref<HTMLDivElement>;
  lazy?: boolean;
}

/** All parts of the eye, from the back to the front, around the middle of the eye. */
export function Layers({ axis, apart, onPart, lazy }: LayersProps) {
  return PARTS.filter((part) => apart < 1 || part !== "stopper").map((part) => {
    const place = VIEWS[axis].parts[part];
    const folder = `/opening/eye/${axis}/${part}`;
    return (
      <div key={part} ref={onPart?.(part)} className={`absolute will-change-transform ${onPart ? "invisible" : ""}`} style={{ ...box(place), transform: shift(axis, part, apart) }}>
        {SHADES.includes(part) && (
          <div className="absolute inset-0 translate-x-[9%] translate-y-[8%] bg-radial from-black/60 from-50% to-transparent to-72%" />
        )}
        <img
          src={`${folder}.webp`}
          srcSet={`${folder}.webp ${Math.round(20 * place[2])}w, ${folder}-2x.webp ${Math.round(40 * place[2])}w`}
          sizes={`calc(${place[2]} * ${MILLIMETER[axis]})`}
          alt=""
          loading={lazy ? "lazy" : undefined}
          fetchPriority="low"
          className="absolute inset-0 h-full w-full max-w-none"
        />
      </div>
    );
  });
}

/** Where a name's line starts, and which way it runs. */
function anchor(axis: Axis, { part, wide, tall }: Name): { side: "above" | "below" | "right"; x: number; y: number } {
  const [left, top, width, height] = opened(axis, part);
  const spot = axis === "wide" ? wide : tall;
  if (typeof spot === "object") {
    const { away } = VIEWS[axis];
    return { side: spot[0], x: spot[1] + GAPS[part] * away[0], y: spot[2] + GAPS[part] * away[1] };
  }
  if (typeof spot === "number") {
    // The part is round, so its edge comes nearer toward the top and the bottom.
    const edge = Math.sqrt(1 - (2 * spot - 1) ** 2);
    return { side: "right", x: left + (width / 2) * (1 + 0.97 * edge), y: top + spot * height };
  }
  return { side: spot === "above" ? "above" : "below", x: left + width / 2, y: spot === "above" ? top : top + height };
}

const STEM = "shrink-0 bg-current";
const LOOKS = {
  above: { frame: "-translate-x-1/2 -translate-y-full flex-col-reverse items-center text-center", stem: "my-1.5 h-6 w-px origin-bottom scale-y-(--drawn,1)" },
  below: { frame: "-translate-x-1/2 flex-col items-center text-center", stem: "my-1.5 h-6 w-px origin-top scale-y-(--drawn,1)" },
  right: { frame: "-translate-y-1/2 items-center", stem: "mx-1.5 h-px origin-left scale-x-(--drawn,1)" },
};

/** The names, each with a thin line to its part. On upright screens they stand in one column. */
export function Names({ axis, onName }: { axis: Axis; onName?: (i: number) => Ref<HTMLLIElement> }) {
  const column = row(axis).right;
  return (
    <ul aria-label="The parts of the eye, from front to back">
      {NAMES.map((name, i) => {
        const { side, x, y } = anchor(axis, name);
        const { frame, stem } = LOOKS[side];
        const reach = side !== "right" ? undefined : axis === "tall" ? { width: mm(column - x) } : { width: mm(9.4) };
        return (
          <li key={name.name} ref={onName?.(i)} className={`absolute flex whitespace-nowrap ${frame} ${onName ? "invisible" : ""}`} style={{ left: mm(x), top: mm(y) }}>
            <span aria-hidden="true" className={`${STEM} ${stem}`} style={reach} />
            <span className="leading-tight">
              <span className="block text-[0.95rem] font-bold sm:text-lg sm:leading-tight">{name.name}</span>
              <span className="block text-sm text-white/85 sm:text-[0.95rem]">{name.does}</span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}
