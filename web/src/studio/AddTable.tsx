/** Three ways to add a table: drop a file, choose a file, or paste cells. */

import { useEffect, useRef, useState } from "react";
import { FileSpreadsheet } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Study } from "./useStudy";

export function AddTable({ study, title, big = false }: { study: Study; title: string; big?: boolean }) {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        void study.open(e.dataTransfer.files[0]);
      }}
      className={`rounded-xl border-2 border-dashed text-center transition-colors ${big ? "px-6 py-10" : "px-4 py-5"} ${
        over ? "border-primary bg-primary/10" : "border-primary/40 bg-card"
      }`}
    >
      <p className={`font-medium ${big ? "text-lg" : "text-sm"}`}>{title}</p>
      <Button
        type="button"
        size="lg"
        className="mt-3"
        variant={big ? "default" : "outline"}
        disabled={study.opening !== null}
        onClick={() => input.current?.click()}
      >
        <FileSpreadsheet aria-hidden /> {study.opening ? `Opening ${study.opening}…` : "Choose a file"}
      </Button>
      <p className="mt-3 text-sm text-muted-foreground">
        Excel, CSV, TSV or Parquet. Or copy the cells and press Ctrl+V (⌘V on a Mac) on this page.
      </p>
      <input
        ref={input}
        type="file"
        tabIndex={-1}
        aria-label={title}
        accept=".xlsx,.xlsm,.csv,.tsv,.txt,.parquet,.pq"
        className="sr-only"
        onChange={(e) => {
          void study.open(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
    </div>
  );
}

/** Take a pasted table anywhere on the page, except inside a field. */
export function usePasteTable(study: Study, enabled: boolean) {
  const paste = useRef(study.paste);
  paste.current = study.paste;

  useEffect(() => {
    if (!enabled) return;

    const onPaste = (e: ClipboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.closest("input, textarea, select")) return;
      const text = e.clipboardData?.getData("text/plain") ?? "";

      // One cell or one word is not a table.
      if (!/[\t\n;,]/.test(text.trim())) return;
      e.preventDefault();
      paste.current(text);
    };

    // A file dropped beside the box must not make the browser leave the page.
    const stop = (e: DragEvent) => e.preventDefault();

    document.addEventListener("paste", onPaste);
    window.addEventListener("dragover", stop);
    window.addEventListener("drop", stop);

    return () => {
      document.removeEventListener("paste", onPaste);
      window.removeEventListener("dragover", stop);
      window.removeEventListener("drop", stop);
    };
  }, [enabled]);
}
