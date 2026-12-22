"use client";

import { useEffect, useRef, useState, type DragEvent } from "react";

const ACCEPT = "image/jpeg,image/png,image/webp,image/tiff,image/bmp,.tif,.tiff,.bmp";

/** Takes a scan by drop, file picker or paste, because many people only have a screenshot. */
export function DropZone({ onFile, className = "" }: { onFile: (file: File) => void; className?: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  useEffect(() => {
    function onPaste(event: ClipboardEvent) {
      const file = event.clipboardData?.files[0];
      if (file?.type.startsWith("image/")) onFile(file);
    }
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [onFile]);

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setOver(false);
    const file = event.dataTransfer.files[0];
    if (file) onFile(file);
  }

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={onDrop}
      className={`relative isolate flex flex-col items-center justify-center gap-6 overflow-hidden px-6 text-center transition-shadow ${
        over ? "shadow-[inset_0_0_0_4px_#fff]" : ""
      } ${className}`}
    >
      <img src="/eye/slice.webp" alt="" className="scan-sweep absolute inset-0 -z-10 h-full w-full object-cover" />
      <p className="text-3xl leading-tight font-bold tracking-tight text-balance sm:text-4xl">
        {over ? "Let go to read it" : "Drop an OCT scan here"}
      </p>
      <button type="button" className="button bg-white text-limbus hover:bg-tear" onClick={() => input.current?.click()}>
        Choose a file
      </button>
      <p className="max-w-[40ch] text-white/85">
        Or paste a screenshot. JPEG, PNG, WebP, TIFF and BMP all work. Your scan is read, then discarded.
      </p>
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        aria-label="Choose an OCT scan"
        className="sr-only"
        tabIndex={-1}
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onFile(file);
        }}
      />
    </div>
  );
}
