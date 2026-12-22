"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect } from "react";
import { DropZone } from "@/components/scan/DropZone";
import { Samples } from "@/components/scan/Samples";
import { useScanDesk } from "@/components/scan/ScanProvider";
import type { SiteScan } from "@/lib/scans";

/** The last stop on the home page: drop a scan here and it opens in the reader, already being read. */
export function ReadYours() {
  const { open } = useScanDesk();
  const router = useRouter();
  useEffect(() => router.prefetch("/studio"), [router]);

  const read = useCallback(
    (source: File | SiteScan) => {
      open(source);
      router.push("/studio");
    },
    [open, router],
  );

  return (
    <section aria-label="Read a scan" className="bg-pupil px-6 pt-10 pb-20 text-white sm:px-10 lg:px-14">
      <DropZone onFile={read} className="min-h-[62svh]" />
      <div className="mx-auto max-w-6xl">
        <Samples onPick={read} />
      </div>
    </section>
  );
}
