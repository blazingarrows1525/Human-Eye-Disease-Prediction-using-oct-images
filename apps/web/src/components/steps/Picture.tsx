import data from "@/data/scans.json";
import { CLASS_NAMES, percent } from "@/lib/content";
import { MIN_CONFIDENCE } from "@/lib/results";

const { steps } = data;
const [uploadWidth, uploadHeight] = steps.upload;
const [inputWidth, inputHeight] = steps.size;
const [left, top, right, bottom] = steps.box;
const STAGE = uploadWidth / uploadHeight;

/** The camera move from the whole upload to the part the model reads, which lands where the model's input has it. */
const fit = Math.min(inputWidth / ((right - left) * uploadWidth), inputHeight / ((bottom - top) * uploadHeight));
const zoom = (fit * uploadWidth) / inputWidth;
const WHOLE = { transform: "none", clipPath: "inset(0)" };
const CLOSE_UP = {
  transform: `translate(${50 - 50 * zoom * (left + right)}%, ${50 - 50 * zoom * (top + bottom)}%) scale(${zoom})`,
  clipPath: `inset(${100 * top}% ${100 * (1 - right)}% ${100 * (1 - bottom)}% ${100 * left}%)`,
};
/** The sheet with the model's maps has one row for each stage, every map at its real size. */
const above = (row: number) => steps.stages.slice(0, row).reduce((sum, { height }) => sum + height, 0);
const SHEET = [steps.stages[0].shown * steps.stages[0].width, above(steps.stages.length)];

/** The same way through the model as flat pictures, for browsers without WebGL and while the scene loads. */
export function Picture({ active }: { active: number }) {
  const [found, resized, twice, mapped, scored, limit, shown] = [0, 1, 2, 3, 4, 5, 6].map((step) => step === active);
  const fade = (on: boolean) => `transition-opacity duration-500 ${on ? "" : "opacity-0"}`;
  return (
    <div className="relative mx-auto" style={{ aspectRatio: STAGE, width: `min(100%, calc(var(--room) * ${STAGE}))`, perspective: "80rem" }}>
      <img
        src={steps.whole}
        alt=""
        className={`absolute inset-0 h-full w-full origin-top-left transition-[transform,clip-path,opacity] duration-1000 ease-[cubic-bezier(0.6,0,0.2,1)] ${found || resized || shown ? "" : "opacity-0"}`}
        style={found || shown ? WHOLE : CLOSE_UP}
      />
      <img src={steps.heat} alt="" className={`absolute inset-0 h-full w-full ${fade(shown)} ${shown ? "delay-800" : ""}`} />
      <div className={`absolute inset-0 overflow-hidden ${fade(found)}`}>
        <span
          className="absolute shadow-[0_0_0_2px_#fff,0_0_0_100vmax_rgb(0_0_0/0.62)]"
          style={{ left: `${100 * left}%`, top: `${100 * top}%`, width: `${100 * (right - left)}%`, height: `${100 * (bottom - top)}%` }}
        />
      </div>

      {[false, true].map((mirrored) => (
        <div
          key={String(mirrored)}
          className={`absolute inset-x-0 top-1/2 transition-[transform,opacity] duration-1000 ease-[cubic-bezier(0.6,0,0.2,1)] ${
            twice || (resized && !mirrored) ? "" : "opacity-0"
          } ${resized ? "delay-700" : ""}`}
          style={{
            transform:
              active < 2
                ? "translateY(-50%) scale(1) rotateY(0deg)"
                : `translateY(${mirrored ? -11 : -89}%) scale(0.72) rotateY(${mirrored ? 180 : 0}deg)`,
          }}
        >
          <img src={steps.input} alt="" className="w-full outline-1 outline-white/60" />
          <p className={`absolute inset-x-0 top-full mt-3 text-center text-white/75 tabular-nums ${fade(resized)}`}>
            {inputWidth} × {inputHeight} pixels
          </p>
        </div>
      ))}

      <div className={`absolute inset-0 grid grid-cols-3 content-center gap-2 ${fade(mapped)}`}>
        {steps.stages.flatMap((stage, row) =>
          [0, 1, 2].map((column) => (
            <span
              key={`${row}-${column}`}
              className="aspect-2/1 [image-rendering:pixelated]"
              style={{
                backgroundImage: `url(${steps.maps})`,
                backgroundSize: `${(100 * SHEET[0]) / stage.width}% ${(100 * SHEET[1]) / stage.height}%`,
                backgroundPosition: `${(100 * column * stage.width) / (SHEET[0] - stage.width)}% ${(100 * above(row)) / (SHEET[1] - stage.height)}%`,
              }}
            />
          )),
        )}
      </div>

      <div className={`absolute inset-0 grid content-center ${fade(scored || limit)}`}>
        <dl className="relative grid gap-3 lg:gap-8">
          {Object.entries(steps.probabilities)
            .sort((a, b) => b[1] - a[1])
            .map(([code, share]) => (
              <div key={code} className="grid grid-cols-[1fr_auto] items-baseline gap-x-4">
                <dt className="lg:text-2xl">{CLASS_NAMES[code]}</dt>
                <dd className="relative z-[1] bg-pupil pl-1 font-bold tabular-nums lg:text-2xl">{share < 0.01 ? "<1%" : percent(share)}</dd>
                <div className="col-span-2 mt-1 h-2.5 bg-white/15 lg:mt-2 lg:h-5">
                  <div
                    className="h-full origin-left bg-white transition-transform duration-700"
                    style={{ width: `${100 * share}%`, transform: `scaleX(${active >= 4 ? 1 : 0})` }}
                  />
                </div>
              </div>
            ))}
          <div className={`absolute -inset-y-3 border-l-2 border-dashed border-[#ffaa00] ${fade(limit)}`} style={{ left: `${100 * MIN_CONFIDENCE}%` }}>
            <span className="absolute -top-1 right-full mr-2 bg-pupil px-1 whitespace-nowrap text-[#ffaa00] lg:text-xl">
              {percent(MIN_CONFIDENCE)}
            </span>
          </div>
        </dl>
      </div>
    </div>
  );
}
