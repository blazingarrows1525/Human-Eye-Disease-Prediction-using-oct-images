"use client";

import { useState } from "react";
import type { EyeResults, Found } from "@/lib/sight/advice";
import { farthestSeat } from "@/lib/sight/field";
import type { Look } from "@/lib/sight/focus";
import type { Setup } from "@/lib/sight/screen";
import { BentTest, CirclePicture } from "./BentTest";
import { Brief, EyesPicture } from "./Brief";
import { CardSize } from "./CardSize";
import { ColorTest } from "./ColorTest";
import { Distance } from "./Distance";
import { DryTest } from "./DryTest";
import { FarTest } from "./FarTest";
import { FieldTest } from "./FieldTest";
import { FieldPicture } from "./FieldPicture";
import { GlassesTest } from "./GlassesTest";
import { GridTest } from "./GridTest";
import { LinesTest } from "./LinesTest";
import { PinholePicture } from "./PinholePicture";
import { SamplePlate } from "./PlatePicture";
import { ReadingTest } from "./ReadingTest";
import { RingTest } from "./RingTest";
import { Signs } from "./Signs";
import { other, type Eye, type Stage } from "./tests";
import { useViewport } from "./useViewport";
import { WarpedGrid } from "./WarpedGrid";

export type Looks = Record<Eye, Look[]>;

interface StageViewProps {
  stage: Stage;
  setup: Setup | null;
  pixelsPerMm: number | null;
  /** Every ring answered so far. */
  looks: Looks;
  distanceNow: () => number | null;
  onSigns: () => void;
  onScreen: (pixelsPerMm: number) => void;
  onDistance: (millimeters: number, watched: boolean) => void;
  onDone: (found: Found, looks?: Partial<Looks>) => void;
  onLeave: () => void;
}

/** One stage of the exam: first what to do, then the test itself. */
export function StageView({ stage, setup, pixelsPerMm, looks, distanceNow, onSigns, onScreen, onDistance, onDone, onLeave }: StageViewProps) {
  const [briefed, setBriefed] = useState(false);
  const go = () => setBriefed(true);

  if (stage.name === "signs") return <Signs onDone={onSigns} onLeave={onLeave} />;
  if (stage.name === "card") return <CardSize onDone={onScreen} />;
  if (stage.name === "distance") return pixelsPerMm && <Distance pixelsPerMm={pixelsPerMm} onDone={onDistance} />;
  if (!setup) return null;

  const first = "eye" in stage && stage.eye === "right";
  const title = "eye" in stage ? `Cover your ${other(stage.eye)} eye` : "";
  const picture = "eye" in stage && <EyesPicture covered={other(stage.eye)} />;
  const found = (what: EyeResults) => ("eye" in stage ? { [stage.eye]: what } : {});
  const again = <p>The same again with your left eye. Same seat, same distance.</p>;

  switch (stage.name) {
    case "sharpness":
      return briefed ? (
        <RingTest kind="sharpness" setup={setup} distanceNow={distanceNow} onDone={(near, answered) => onDone(found({ near }), { [stage.eye]: answered })} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>You’ll see rings with a gap. Tap the side the gap is on, or press that arrow key. For corners, press two arrows together.</p>
              <p>They get small fast. When you can’t tell, guess: right and wrong guesses are how the test finds your limit.</p>
              <p>Keep your glasses or lenses on if you use them for screens, and don’t lean in or squint.</p>
            </>
          ) : (
            again
          )}
        </Brief>
      );
    case "far":
      return (
        <FarTest
          pixelsPerMm={setup.pixelsPerMm}
          onDone={({ right, left }) => onDone({ right: { far: right.far }, left: { far: left.far } }, { right: right.looks, left: left.looks })}
        />
      );
    case "glasses":
      return briefed ? (
        <GlassesTest setup={setup} before={looks[stage.eye]} onDone={(focus) => onDone(found({ focus }))} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>
                Short-sighted eyes see sharply only up to a certain distance, and that distance tells the power of the glasses. So you’ll look
                at rings from three distances, with a sheet of paper as the ruler.
              </p>
              <p>
                Wear the same as in the tests before. With nothing on your eyes you’ll learn what glasses they need. With glasses on you’ll
                learn what is missing from them.
              </p>
            </>
          ) : (
            <p>The same again with your left eye. Keep the sheet of paper at hand.</p>
          )}
        </Brief>
      );
    case "lines":
      return briefed ? (
        <LinesTest setup={setup} onDone={(lines) => onDone(found({ lines }))} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>Next comes a fan of lines that are all equally black. With astigmatism, some of them look darker or sharper than the rest.</p>
              <p>If one stands out, tap it. The fan turns a little each time, to check that it’s your eye and not the screen.</p>
            </>
          ) : (
            again
          )}
        </Brief>
      );
    case "reading":
      return briefed ? (
        <ReadingTest setup={setup} onDone={(reading) => onDone(reading ? { reading } : {})} />
      ) : (
        <Brief title="Read with both eyes" picture={<EyesPicture />} onStart={go}>
          <p>Put on your reading glasses if you have some. Stay {Math.round(setup.distance / 10)} centimeters away.</p>
          <p>Each sentence is timed. After it you’re asked for one word, so don’t skim.</p>
        </Brief>
      );
    case "pinhole":
      return briefed ? (
        <RingTest kind="pinhole" setup={setup} distanceNow={distanceNow} onDone={(pinhole) => onDone(found({ pinhole }))} />
      ) : (
        <Brief title={first ? "Make a pinhole" : title} picture={first ? <PinholePicture /> : picture} onStart={go}>
          {first ? (
            <>
              <p>Push a pin through a piece of dark cardboard or folded foil. The hole should be about a millimeter wide.</p>
              <p>
                Cover your left eye and look through the hole with your right eye, from as close as you can. It gets darker, and that’s fine. Then
                find the gaps in the rings again.
              </p>
            </>
          ) : (
            <p>Now look through the pinhole with your left eye.</p>
          )}
        </Brief>
      );
    case "contrast":
      return briefed ? (
        <RingTest kind="contrast" setup={setup} distanceNow={distanceNow} onDone={(contrast) => onDone({ contrast })} />
      ) : (
        <Brief title="Now both eyes" picture={<EyesPicture />} onStart={go}>
          <p>This time the rings stay large and fade instead. Say where the gap is, and guess when it’s gone.</p>
          <p>Turn your screen’s brightness up, and turn away from windows and lamps that reflect in it.</p>
        </Brief>
      );
    case "color":
      return briefed ? (
        <ColorTest setup={setup} onDone={(color) => onDone({ color })} />
      ) : (
        <Brief dark title="Find the colored ring" picture={<SamplePlate className="w-full max-w-sm" />} onStart={go}>
          <p>Some of the dots have a tint, and together they make a ring with one gap: right, top, left or bottom. This one opens at the top.</p>
          <p>Turn off night light and other filters that make your screen warmer, and take off tinted glasses.</p>
        </Brief>
      );
    case "grid":
      return briefed ? (
        <GridTest setup={setup} onDone={(grid) => onDone(found({ grid }))} />
      ) : (
        <Brief title={title} picture={<WarpedGrid className="w-full max-w-sm" />} onStart={go}>
          {first ? (
            <>
              <p>Next comes a grid with a dot in the middle. Look only at the dot, and notice the lines around it without looking at them.</p>
              <p>A healthy eye sees straight lines. With a swollen macula some bend, blur or vanish, as in this picture.</p>
            </>
          ) : (
            <p>The same again with your left eye. Look only at the dot.</p>
          )}
        </Brief>
      );
    case "field":
      return <Field key={stage.eye} eye={stage.eye} setup={setup} briefed={briefed} onStart={go} onDone={onDone} />;
    case "bent":
      return briefed ? (
        <BentTest setup={setup} onDone={(bent) => onDone(found({ bent }))} />
      ) : (
        <Brief
          title={title}
          picture={
            <div className="grid justify-items-center gap-3">
              <CirclePicture radius={130} thickness={19} bend={9} turn={0.4} dpr={1} />
              <p>This one isn’t round.</p>
            </div>
          }
          onStart={go}
        >
          {first ? (
            <>
              <p>You’ll see four soft circles. Three are perfectly round, and one swings in and out a little, like the one in this picture.</p>
              <p>Find it and tap it. The difference gets very small. If you can’t tell, guess.</p>
            </>
          ) : (
            again
          )}
        </Brief>
      );
    case "dry":
      return <DryTest onDone={(dry) => onDone({ dry })} />;
  }
}

/** A screen reaches far enough to the side only for somebody who sits close to it. */
const CLOSEST = 250;

interface FieldProps {
  eye: Eye;
  setup: Setup;
  briefed: boolean;
  onStart: () => void;
  onDone: (found: Found) => void;
}

function Field({ eye, setup, briefed, onStart, onDone }: FieldProps) {
  const { width, height, dpr } = useViewport();
  const mm = setup.pixelsPerMm / dpr;
  // The bar at the top and the line at the bottom take some of the height.
  const farthest = 10 * Math.floor(farthestSeat(width / mm, (height - 92) / mm) / 10);
  const distance = Math.min(setup.distance, farthest);

  if (farthest < CLOSEST) {
    return (
      <div className="max-w-xl">
        <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">This screen is too small</h2>
        <p className="mt-5 text-lg">
          Side vision needs a screen that fills more of your sight. Open this page on a computer or a tablet for this test.
          {width < height && " On a tablet, turning it sideways helps too."}
        </p>
        <button type="button" autoFocus data-main className="button mt-7 bg-white text-limbus hover:bg-tear" onClick={() => onDone({})}>
          Skip it
        </button>
      </div>
    );
  }
  if (briefed) return <FieldTest eye={eye} pixelsPerMm={setup.pixelsPerMm} distance={distance} onDone={(field) => onDone({ [eye]: { field } })} />;
  return (
    <Brief dark title={`Cover your ${other(eye)} eye`} picture={<FieldPicture className="w-full max-w-md" />} onStart={onStart}>
      {eye === "right" ? (
        <>
          <p>Look at the cross. Now and then a faint dot flashes somewhere around it. Click where it was, and keep looking there: that is where the cross goes next.</p>
          <p>If you see nothing, do nothing. Nobody sees every dot, and some flashes are blanks.</p>
        </>
      ) : (
        <p>The same again with your left eye.</p>
      )}
      {distance < setup.distance && (
        <p>
          <strong>Sit closer for this one: {Math.round(distance / 10)} centimeters</strong> from the screen, so that it reaches far enough to the
          side.
        </p>
      )}
    </Brief>
  );
}
