"use client";

import { useState, type ReactNode } from "react";
import type { EyeResults, Found } from "@/lib/sight/advice";
import { farthestSeat } from "@/lib/sight/field";
import { startFocus, type Answer } from "@/lib/sight/focus";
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
import { GridTest } from "./GridTest";
import { LensPicker } from "./LensPicker";
import { LinesTest } from "./LinesTest";
import { PinholePicture } from "./PinholePicture";
import { SamplePlate } from "./PlatePicture";
import { ReadingTest } from "./ReadingTest";
import { RingsByPaper } from "./RingsByPaper";
import { RingTest } from "./RingTest";
import { Signs } from "./Signs";
import { other, type Eye, type Stage, type TestName } from "./tests";
import { TintTest } from "./TintTest";
import { useViewport } from "./useViewport";
import { WarpedGrid } from "./WarpedGrid";
import { Wear } from "./Wear";

/** Everything each eye has answered, test by test. */
export type Answers = Record<Eye, Partial<Record<TestName, Answer[]>>>;

interface StageViewProps {
  stage: Stage;
  /** Whether this test wasn't on the screen a moment ago for the other eye. */
  first: boolean;
  setup: Setup | null;
  pixelsPerMm: number | null;
  answers: Answers;
  /** Whether glasses or contact lenses stay on, once that is known. */
  worn: boolean | null;
  /** The power of the reading glasses at hand, 0 when there are none, and nothing before anybody asked. */
  lens: number | null;
  distanceNow: () => number | null;
  onSigns: () => void;
  onWear: (worn: boolean) => void;
  onLens: (power: number) => void;
  onScreen: (pixelsPerMm: number) => void;
  onDistance: (millimeters: number, watched: boolean) => void;
  onDone: (found: Found, answered?: Partial<Record<Eye, Answer[]>>) => void;
  onLeave: () => void;
}

const ROUNDS = { glasses: 24, lens: 16, close: 16 };
/** An eye this short-sighted is out of focus at arm's length without any help. */
const SHORT_ENOUGH = -1.75;

/** One stage of the exam: first what to do, then the test itself. */
export function StageView({ stage, first, setup, pixelsPerMm, answers, worn, lens, distanceNow, onSigns, onWear, onLens, onScreen, onDistance, onDone, onLeave }: StageViewProps) {
  const [briefed, setBriefed] = useState(false);
  const go = () => setBriefed(true);
  const [before] = useState(() => ("eye" in stage ? Object.values(answers[stage.eye]).flat() : []));
  const [known] = useState(() => (["lens", "tint", "lines"].includes(stage.name) ? startFocus(before).result() : null));

  if (stage.name === "signs") return <Signs onDone={onSigns} onLeave={onLeave} />;
  if (stage.name === "wear") return <Wear onDone={onWear} />;
  if (stage.name === "card") return <CardSize onDone={onScreen} />;
  if (stage.name === "distance") return pixelsPerMm && <Distance pixelsPerMm={pixelsPerMm} onDone={onDistance} />;
  if (!setup) return null;

  const title = "eye" in stage ? `Cover your ${other(stage.eye)} eye` : "";
  const picture = "eye" in stage && <EyesPicture covered={other(stage.eye)} />;
  const found = (what: EyeResults) => ("eye" in stage ? { [stage.eye]: what } : {});
  const again = <p>The same again with your left eye. Same seat, same distance.</p>;
  const glassesBack = worn === false && <p>If you took your glasses off, put them back on now.</p>;
  const lensOff = Boolean(lens) && <p>Take the reading glasses off again.</p>;

  // Astigmatism and the two colors only show when the screen is too far away to focus on. Reading glasses see to that.
  const shortEnough = Boolean(known && known.glasses <= SHORT_ENOUGH && known.high < -0.75);
  const through = shortEnough ? 0 : (lens ?? 0);
  const pickLens = !shortEnough && lens === null && (
    <LensPicker
      needed={stage.name === "lens"}
      onPick={(power) => {
        onLens(power);
        if (power || stage.name !== "lens") go();
      }}
    />
  );
  const lensHint = shortEnough
    ? Boolean(lens) && <p>Take the reading glasses off for this eye. It doesn’t need them here.</p>
    : lens === 0
      ? <p>Without reading glasses this only works for short-sighted eyes, so the answer may stay open.</p>
      : <p>{lens ? `Look through the +${lens.toFixed(2)} reading glasses, with nothing else in front of your eye.` : "Put on reading glasses for this, if there are some around. Without them, an eye that isn’t short-sighted just focuses harder and hides what this test looks for."}</p>;

  switch (stage.name) {
    case "sharpness":
      return briefed ? (
        <RingTest kind="sharpness" setup={setup} distanceNow={distanceNow} onDone={(near, looks) => onDone(found({ near }), { [stage.eye]: looks })} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>You’ll see rings with a gap. Tap the side the gap is on, or press that arrow key. For corners, press two arrows together.</p>
              <p>They get small fast. When you can’t tell, guess: right and wrong guesses are how the test finds your limit.</p>
              <p>Don’t lean in or squint, even if everything is blurry.</p>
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
        <RingsByPaper eye={stage.eye} setup={setup} before={before} rounds={ROUNDS.glasses} distanceNow={distanceNow} onDone={(looks) => onDone({}, { [stage.eye]: looks })} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>
                Short-sighted eyes see sharply only up to a certain distance, and that distance tells the power. So you’ll look at rings from
                a few distances, with a sheet of paper as the ruler.
              </p>
              <p>Get up to three sheets of paper.</p>
            </>
          ) : (
            <p>The same again with your left eye. Keep the paper at hand.</p>
          )}
        </Brief>
      );
    case "lens":
      if (shortEnough) {
        return (
          <div className="max-w-xl">
            <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">Your {stage.eye} eye can skip this one</h2>
            <p className="mt-5 text-lg">It’s short-sighted enough to measure without a lens, and the other tests already do that.</p>
            <button type="button" autoFocus data-main className="button mt-7 bg-limbus text-white hover:bg-iris" onClick={() => onDone({})}>
              Go on
            </button>
          </div>
        );
      }
      return briefed ? (
        <RingsByPaper eye={stage.eye} setup={setup} before={before} rounds={ROUNDS.lens} lens={through} distanceNow={distanceNow} onDone={(looks) => onDone({}, { [stage.eye]: looks })} />
      ) : (
        <Brief title={pickLens ? "Borrow some reading glasses" : title} picture={<EyesPicture covered={other(stage.eye)} glasses />} onStart={go} actions={pickLens}>
          {pickLens ? (
            <>
              <p>Any pair from a drugstore will do. They make every eye short-sighted by exactly the number on them, and so even a plus power shows up on a desk.</p>
              <p>Put them on and <strong>cover your {other(stage.eye)} eye</strong>. Things beyond your hand turn blurry, and that’s how it should be.</p>
            </>
          ) : (
            <p>The same again with your {stage.eye} eye. Keep the +{through.toFixed(2)} reading glasses on.</p>
          )}
        </Brief>
      );
    case "tint":
      return briefed ? (
        <TintTest eye={stage.eye} setup={setup} before={before} lens={through} distanceNow={distanceNow} onDone={(tints) => onDone({}, { [stage.eye]: tints })} />
      ) : (
        <Brief title={title} picture={<EyesPicture covered={other(stage.eye)} glasses={through > 0} />} onStart={go} actions={pickLens}>
          {first && (
            <>
              <p>You’ll see black rings on red and on green. Tap the side where they look sharper and blacker. If you can’t tell, both are the same.</p>
              <p>Look at the rings, not at the colors. It even works if you can’t tell red from green.</p>
            </>
          )}
          {lensHint}
        </Brief>
      );
    case "lines":
      return briefed && known ? (
        <LinesTest eye={stage.eye} setup={setup} known={known} lens={through} distanceNow={distanceNow} onDone={(lines, power) => onDone(found({ lines, ...(power && { powers: { lines: power } }) }))} />
      ) : (
        <Brief title={title} picture={<EyesPicture covered={other(stage.eye)} glasses={through > 0} />} onStart={go} actions={pickLens}>
          {first && (
            <p>
              Next comes a fan of lines that are all equally black. If one looks darker or sharper than the rest, tap it. If one really stands
              out, a second part measures how many diopters are behind it.
            </p>
          )}
          {lensHint}
        </Brief>
      );
    case "close":
      return briefed ? (
        <RingsByPaper eye={stage.eye} setup={setup} before={before} rounds={ROUNDS.close} wanted="add" distanceNow={distanceNow} onDone={(looks) => onDone({}, { [stage.eye]: looks })} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>From your forties on, the lens in your eye stiffens and near things blur. Rings from very close show how much focus is left.</p>
              <p>You need paper as a ruler again.</p>
              {lensOff}
            </>
          ) : (
            <p>The same again with your left eye. Keep the paper at hand.</p>
          )}
        </Brief>
      );
    case "reading":
      return briefed ? (
        <ReadingTest eye={stage.eye} setup={setup} onDone={(reading, looks) => onDone(reading ? found({ reading }) : {}, { [stage.eye]: looks })} />
      ) : (
        <Brief title={title} picture={picture} onStart={go}>
          {first ? (
            <>
              <p>Each sentence is timed. After it you’re asked for one word, so don’t skim. Stay {Math.round(setup.distance / 10)} centimeters away.</p>
              {lensOff}
            </>
          ) : (
            <p>Now read with your left eye. These are other sentences.</p>
          )}
        </Brief>
      );
    case "pinhole":
      return briefed ? (
        <RingTest kind="pinhole" setup={setup} distanceNow={distanceNow} onDone={(pinhole, looks) => onDone(found({ pinhole }), { [stage.eye]: looks.map((look) => ({ ...look, pinhole: true })) })} />
      ) : (
        <Brief title={first ? "Make a pinhole" : title} picture={first ? <PinholePicture /> : picture} onStart={go}>
          {first ? (
            <>
              <p>Push a pin through a piece of dark cardboard or folded foil. The hole should be about a millimeter wide.</p>
              <p>
                Cover your {other(stage.eye)} eye and look through the hole with your {stage.eye} eye, from as close as you can. It gets darker, and
                that’s fine. Then find the gaps in the rings again.
              </p>
              {lensOff}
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
          {glassesBack}
          <p>Turn your screen’s brightness up, and turn away from windows and lamps that reflect in it.</p>
        </Brief>
      );
    case "color":
      return briefed ? (
        <ColorTest setup={setup} onDone={(color) => onDone({ color })} />
      ) : (
        <Brief dark title="Find the colored ring" picture={<SamplePlate className="w-full max-w-sm" />} onStart={go}>
          <p>Some of the dots have a tint, and together they make a ring with one gap: right, top, left or bottom. This one opens at the top.</p>
          {glassesBack}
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
              {glassesBack}
            </>
          ) : (
            <p>The same again with your left eye. Look only at the dot.</p>
          )}
        </Brief>
      );
    case "field":
      return <Field key={stage.eye} eye={stage.eye} setup={setup} note={glassesBack} briefed={briefed} onStart={go} onDone={onDone} />;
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
              {glassesBack}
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
  note: ReactNode;
  briefed: boolean;
  onStart: () => void;
  onDone: (found: Found) => void;
}

function Field({ eye, setup, note, briefed, onStart, onDone }: FieldProps) {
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
          {note}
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
