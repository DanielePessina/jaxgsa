/** Dev-only page with the three interface directions. It is not part of the build. */

import { useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/geist-sans/400.css";
import "@fontsource/geist-sans/500.css";
import "../index.css";
import { ThemeToggle } from "@/site/ThemeToggle";
import { usePasteTable } from "./parts";
import { Report } from "./Report";
import { StepByStep } from "./StepByStep";
import { TableFirst } from "./TableFirst";
import { useStudy } from "./useStudy";

const DIRECTIONS = [
  { id: "table", label: "1 Table", View: TableFirst },
  { id: "steps", label: "2 Questions", View: StepByStep },
  { id: "report", label: "3 Report", View: Report },
];

function Prototype({ id }: { id: string }) {
  const study = useStudy();
  usePasteTable(study);
  const { View } = DIRECTIONS.find((d) => d.id === id) ?? DIRECTIONS[0];

  return (
    <>
      <div className="flex justify-end pt-3">
        {study.kind !== null && <button type="button" className="cursor-pointer text-sm text-muted-foreground hover:text-foreground" onClick={study.reset}>Start again</button>}
      </div>
      <View study={study} />
    </>
  );
}

function Page() {
  const [id, setId] = useState(() => new URLSearchParams(location.search).get("d") ?? "table");

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-border bg-background/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] items-center gap-4 px-4 py-2 sm:px-6">
          <span className="font-semibold tracking-tight max-sm:hidden">jaxgsa studio</span>
          <nav aria-label="Prototype" className="flex gap-1">
            {DIRECTIONS.map((d) => (
              <a key={d.id} href={`?d=${d.id}`} aria-current={d.id === id ? "page" : undefined} onClick={(e) => { e.preventDefault(); history.replaceState(null, "", `?d=${d.id}`); setId(d.id); }} className={`rounded-full px-3 py-1 text-sm ${d.id === id ? "bg-primary text-primary-foreground" : "hover:bg-muted"}`}>{d.label}</a>
            ))}
          </nav>
          <span className="ml-auto"><ThemeToggle /></span>
        </div>
      </header>
      <main className="mx-auto max-w-[1600px] px-4 pb-16 sm:px-6"><Prototype key={id} id={id} /></main>
    </div>
  );
}

const root = document.getElementById("root");

if (root) createRoot(root).render(<Page />);
