/** Three ways to add a table: drop a file, choose a file, or paste cells. */

import { useEffect, useRef, useState, type ReactNode } from "react";
import { FileSpreadsheet } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Study } from "./useStudy";

const ACCEPT = ".xlsx,.xlsm,.csv,.tsv,.txt,.parquet,.pq";

/** A button that opens the file chooser. `label` names the file field behind it. */
export function FileButton({ study, label, big = false, children }: { study: Study; label: string; big?: boolean; children: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);

  return (
    <>
      <Button
        type="button"
        size="lg"
        className={big ? "mt-3" : undefined}
        variant={big ? "default" : "outline"}
        disabled={study.opening !== null}
        onClick={() => input.current?.click()}
      >
        <FileSpreadsheet aria-hidden /> {children}
      </Button>
      <input
        ref={input}
        type="file"
        tabIndex={-1}
        aria-label={label}
        accept={ACCEPT}
        className="sr-only"
        onChange={(e) => {
          void study.open(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
    </>
  );
}

export function AddTable({ study, title, big = false }: { study: Study; title: string; big?: boolean }) {
  const [over, setOver] = useState(false);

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
      }}
      className={`rounded-xl border-2 border-dashed text-center transition-colors ${big ? "px-6 py-10" : "px-4 py-5"} ${
        over ? "border-primary bg-primary/10" : "border-primary/40 bg-card"
      }`}
    >
      <p className={`font-medium ${big ? "text-lg" : "text-sm"}`}>{title}</p>
      <FileButton study={study} label={title} big={big}>
        {study.opening ? `Opening ${study.opening}…` : "Choose a file"}
      </FileButton>
      <p className="mt-3 text-sm text-muted-foreground">
        Excel, CSV, TSV or Parquet. Or copy the cells and press Ctrl+V (⌘V on a Mac) on this page.
      </p>
    </div>
  );
}

/** Take a table that is pasted or dropped anywhere on the page. A paste into a field stays there. */
export function useAnywhere(study: Study, enabled: boolean) {
  const latest = useRef(study);
  latest.current = study;

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (!enabled || (e.target instanceof HTMLElement && e.target.closest("input, textarea, select"))) return;
      const text = e.clipboardData?.getData("text/plain") ?? "";

      // One cell or one word is not a table.
      if (!/[\t\n;,]/.test(text.trim())) return;
      e.preventDefault();
      latest.current.paste(text);
    };

    // Without this, a file dropped on the page makes the browser leave it.
    const stop = (e: DragEvent) => e.preventDefault();

    const onDrop = (e: DragEvent) => {
      e.preventDefault();

      if (enabled) void latest.current.open(e.dataTransfer?.files[0]);
    };

    document.addEventListener("paste", onPaste);
    window.addEventListener("dragover", stop);
    window.addEventListener("drop", onDrop);

    return () => {
      document.removeEventListener("paste", onPaste);
      window.removeEventListener("dragover", stop);
      window.removeEventListener("drop", onDrop);
    };
  }, [enabled]);
}
