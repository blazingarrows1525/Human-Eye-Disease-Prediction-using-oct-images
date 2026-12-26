"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { PAGES } from "@/lib/content";

export function SiteHeader() {
  const pathname = usePathname();
  const overScene = pathname === "/";

  return (
    <header className={overScene ? "absolute inset-x-0 top-0 z-10 bg-linear-to-b from-black/85 to-transparent pb-10 text-white" : "border-b border-limbus/15"}>
      <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-2 px-6 py-4 sm:px-10 lg:px-14">
        <Link href="/" className="text-xl font-bold tracking-tight">
          RetinaScope AI
        </Link>
        <nav aria-label="Main" className="-mx-1 flex w-[calc(100%+0.5rem)] flex-wrap justify-between sm:-mx-3 sm:w-auto print:hidden">
          {PAGES.map((page) => (
            <Link
              key={page.href}
              href={page.href}
              aria-current={pathname === page.href ? "page" : undefined}
              className="px-[0.8vw] py-1.5 text-[length:min(0.9rem,3.5vw)] decoration-2 underline-offset-8 hover:underline aria-[current=page]:font-bold aria-[current=page]:underline sm:px-3 sm:text-base"
            >
              {page.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
