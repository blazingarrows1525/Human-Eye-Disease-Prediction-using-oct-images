import type { ReactNode } from "react";

/** How every inner page opens: chart letters, with a plain sentence beside them. */
export function PageTitle({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div className="grid gap-x-16 gap-y-8 px-6 pt-14 pb-12 sm:px-10 lg:grid-cols-2 lg:items-end lg:px-14 lg:pt-20">
      <h1 className="chart-title text-[length:min(3rem,12.6vw)] leading-none sm:text-7xl">{title}</h1>
      <p className="max-w-[46ch] text-xl leading-snug">{children}</p>
    </div>
  );
}
