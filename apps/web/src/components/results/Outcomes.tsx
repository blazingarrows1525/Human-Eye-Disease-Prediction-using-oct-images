import { tally, TESTS } from "@/lib/results";

const PARTS = [
  { label: "Right", color: "bg-iris" },
  { label: "Not sure", color: "bg-[#a0babe]" },
  { label: "Wrong", color: "bg-vessel" },
];

/** What the model told people on each scanner, as one bar per 100% of the sick eyes and of the healthy ones. */
export function Outcomes() {
  return (
    <div>
      <ul className="flex flex-wrap gap-x-6 gap-y-2">
        {PARTS.map((part) => (
          <li key={part.label} className="flex items-center gap-2">
            <span aria-hidden="true" className={`h-3 w-5 ${part.color}`} />
            {part.label}
          </li>
        ))}
      </ul>
      <div className="mt-8 grid gap-12">
        {TESTS.map((test) => {
          const now = tally(test.current);
          return (
            <div key={test.id} className="grid gap-x-12 gap-y-4 lg:grid-cols-[18rem_1fr]">
              <div>
                <h3 className="text-2xl leading-tight font-bold tracking-tight">{test.scanner}</h3>
                <p className="mt-1">{test.training}</p>
              </div>
              <div className="grid gap-5">
                <Bar who="scans of sick eyes" parts={[now.sick - now.sickMissed - now.sickUnsure, now.sickUnsure, now.sickMissed]} />
                <Bar who="scans of healthy eyes" parts={[now.healthy - now.healthyUnsure - now.healthyFlagged, now.healthyUnsure, now.healthyFlagged]} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Bar({ who, parts }: { who: string; parts: number[] }) {
  const total = parts.reduce((sum, n) => sum + n, 0);
  return (
    <div>
      <p className="flex flex-wrap justify-between gap-x-6">
        <span className="font-bold">
          {total.toLocaleString("en-US")} {who}
        </span>
        <span className="tabular-nums">
          {PARTS.map((part, i) => `${parts[i].toLocaleString("en-US")} ${part.label.toLowerCase()}`).join(", ")}
        </span>
      </p>
      <div aria-hidden="true" className="mt-2 flex h-6 gap-0.5">
        {parts.map((n, i) =>
          n > 0 ? <span key={PARTS[i].label} className={`min-w-1 rounded-xs ${PARTS[i].color}`} style={{ flexGrow: n, flexBasis: 0 }} /> : null,
        )}
      </div>
    </div>
  );
}
