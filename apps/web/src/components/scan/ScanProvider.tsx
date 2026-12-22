"use client";

import { createContext, use, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ReaderError, readScan, type Reading } from "@/lib/api";
import type { SiteScan } from "@/lib/scans";

export interface OpenScan {
  name: string;
  url: string;
  /** Set when this is one of the site's own scans, whose diagnosis is known. */
  sample?: SiteScan;
}

export type Desk =
  | { step: "empty" }
  | { step: "reading"; scan: OpenScan }
  | { step: "read"; scan: OpenScan; reading: Reading }
  | { step: "failed"; scan: OpenScan; message: string; source: File | SiteScan };

interface ScanDesk {
  desk: Desk;
  open: (source: File | SiteScan) => void;
  clear: () => void;
}

const DeskContext = createContext<ScanDesk | null>(null);

export function useScanDesk(): ScanDesk {
  const value = use(DeskContext);
  if (!value) throw new Error("useScanDesk needs a ScanProvider above it");
  return value;
}

/** Holds the one scan being read, so it can be dropped on any page and stays put while the visitor looks around. */
export function ScanProvider({ children }: { children: ReactNode }) {
  const [desk, setDesk] = useState<Desk>({ step: "empty" });
  const job = useRef<AbortController | null>(null);
  const objectUrl = useRef<string | null>(null);

  const stop = useCallback(() => {
    job.current?.abort();
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = null;
  }, []);

  const open = useCallback(
    async (source: File | SiteScan) => {
      stop();
      const mine = new AbortController();
      job.current = mine;
      const upload = source instanceof File;
      if (upload) objectUrl.current = URL.createObjectURL(source);
      const scan: OpenScan = upload
        ? { name: source.name || "Pasted scan", url: objectUrl.current as string }
        : { name: source.name, url: source.src, sample: source };
      setDesk({ step: "reading", scan });
      try {
        const file = upload ? source : await (await fetch(source.src, { signal: mine.signal })).blob();
        const reading = await readScan(file, mine.signal);
        // A newer scan aborts this one, so a slow answer can never land on the wrong picture.
        if (!mine.signal.aborted) setDesk({ step: "read", scan, reading });
      } catch (error) {
        if (mine.signal.aborted) return;
        const message = error instanceof ReaderError ? error.message : "This scan couldn’t be opened. Try another file.";
        setDesk({ step: "failed", scan, message, source });
      }
    },
    [stop],
  );

  const clear = useCallback(() => {
    stop();
    setDesk({ step: "empty" });
  }, [stop]);

  useEffect(() => stop, [stop]);

  const value = useMemo(() => ({ desk, open, clear }), [desk, open, clear]);
  return <DeskContext value={value}>{children}</DeskContext>;
}
