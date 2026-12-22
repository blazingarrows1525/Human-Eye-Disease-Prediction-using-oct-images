import { SAMPLES, type SiteScan } from "@/lib/scans";

/** Real scans from people the model never trained on, for visitors without one of their own. */
export function Samples({ onPick, current }: { onPick: (scan: SiteScan) => void; current?: string }) {
  return (
    <div>
      <p className="text-white/75">Don’t have a scan? These are real, and new to the model.</p>
      <ul className="mt-3 grid grid-cols-2 gap-x-4 gap-y-5 sm:grid-cols-4">
        {SAMPLES.map((scan) => (
          <li key={scan.id}>
            <button
              type="button"
              onClick={() => onPick(scan)}
              aria-current={current === scan.id || undefined}
              className="group w-full text-left"
            >
              <img
                src={scan.thumb}
                alt=""
                loading="lazy"
                className="aspect-[2.3] w-full bg-black object-cover opacity-80 outline-1 outline-white/30 transition group-hover:opacity-100 group-hover:outline-white group-aria-[current]:opacity-100 group-aria-[current]:outline-3 group-aria-[current]:outline-white"
              />
              <span className="mt-1.5 block text-base leading-tight">{scan.name}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
