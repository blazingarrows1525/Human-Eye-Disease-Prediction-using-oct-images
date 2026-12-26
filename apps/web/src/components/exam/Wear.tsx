interface WearProps {
  onDone: (worn: boolean) => void;
}

/** A power only means something when it's clear what was in front of the eye. */
export function Wear({ onDone }: WearProps) {
  return (
    <div className="max-w-3xl">
      <h2 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl">Take your glasses off</h2>
      <div className="mt-5 grid max-w-[54ch] gap-3 text-lg">
        <p>Then you learn the whole power of each eye, like the one on a prescription. Contact lenses count as glasses.</p>
        <p>It’s fine if things get blurry. Keep your glasses within reach, put them on to read what to do next, and take them off again for the rings.</p>
      </div>
      <div className="mt-8 flex flex-wrap gap-3">
        <button type="button" autoFocus data-main className="button bg-limbus text-white hover:bg-iris" onClick={() => onDone(false)}>
          Nothing on my eyes
        </button>
        <button type="button" className="button bg-tear hover:brightness-94" onClick={() => onDone(true)}>
          I’m keeping glasses or contacts on
        </button>
      </div>
      <p className="mt-5 max-w-[54ch] text-base">If you keep them on, you learn what is missing from them. Then leave them on for all tests in this part.</p>
    </div>
  );
}
