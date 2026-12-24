/** The page: the table on the left, its results on the right. It opens with an example. */

import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { FileSpreadsheet, FolderOpen, TableProperties, Upload } from "lucide-react";
import { useDropzone } from "react-dropzone";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Separator } from "@/components/ui/separator";
import { BLOOD_LICENCES } from "@/site/bloodLicences";
import { ThemeToggle } from "@/site/ThemeToggle";
import { EngineSwitch, useEngine } from "@/studio/EngineSwitch";
import { ENGINES } from "@/studio/engines";
import { METHOD_FACTS } from "@/studio/methodFacts";
import { ResultsPane } from "@/studio/ResultsPane";
import { TablePane } from "@/studio/TablePane";
import { useStudy } from "@/studio/useStudy";

const RunTableDialog = lazy(() => import("@/studio/RunTableDialog"));

const queryClient = new QueryClient({
  defaultOptions: {
    // Nothing comes from a server: a result never goes stale, and a second try gives the same.
    queries: { staleTime: Infinity, gcTime: 60_000, retry: false, networkMode: "always", structuralSharing: false, refetchOnMount: false },
    mutations: { networkMode: "always" },
  },
});

/** Take a table that is pasted anywhere on the page. A paste into a field stays there. */
function usePastedTable(onTable: (text: string) => void) {
  const latest = useRef(onTable);
  latest.current = onTable;

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (e.defaultPrevented || (e.target instanceof HTMLElement && e.target.closest("input, textarea, [role=dialog]"))) return;
      const text = e.clipboardData?.getData("text/plain") ?? "";

      // One cell or one word is not a table.
      if (!/[\t\n;,]/.test(text.trim())) return;
      e.preventDefault();
      latest.current(text);
    };

    document.addEventListener("paste", onPaste);

    return () => document.removeEventListener("paste", onPaste);
  }, []);
}

function Page() {
  const [engine, setEngine] = useEngine();
  const study = useStudy(engine);
  const [asking, setAsking] = useState(false);

  const { getRootProps, getInputProps, open, isDragActive } = useDropzone({
    noClick: true, noKeyboard: true, multiple: false, disabled: asking,
    // The reader names the formats it cannot open, and says what to do instead.
    onDrop: ([file]) => file && study.openFile(file),
  });

  usePastedTable(study.openText);
  const name = study.opening ? `Opening ${study.opening}` : (study.raw?.source ?? (study.recipe ? `${METHOD_FACTS[study.recipe.method].title} run table` : ""));

  return (
    <div {...getRootProps()} className="relative flex h-dvh min-w-4xl flex-col outline-none">
      <header className="studio-header flex h-14 shrink-0 items-center gap-4 border-b bg-card px-4 text-foreground">
        <span className="font-semibold">jaxgsa <span className="font-normal text-muted-foreground">studio</span></span>
        <Separator orientation="vertical" className="my-4" />
        <span className="flex min-w-0 items-center gap-2 text-sm">
          <FileSpreadsheet aria-hidden className="size-4 shrink-0 text-muted-foreground" />
          <h1 className="truncate font-medium">{name}</h1>
          {study.view.example && !study.opening && <Badge variant="secondary">Example</Badge>}
        </span>
        <span className="ml-auto flex shrink-0 items-center gap-2">
          {!study.view.example && <Button variant="ghost" onClick={study.openExample}>Show the example</Button>}
          <Button variant="outline" onClick={() => setAsking(true)}><TableProperties aria-hidden /> Make a run table</Button>
          <Button onClick={open}><FolderOpen aria-hidden /> Open your file</Button>
          <EngineSwitch engine={engine} onChange={setEngine} />
          <ThemeToggle />
        </span>
        <input {...getInputProps({ "aria-label": "Table file" })} />
      </header>
      <main className="min-h-0 flex-1">
        <ResizablePanelGroup orientation="horizontal">
          <ResizablePanel defaultSize="64%" minSize="35%"><TablePane study={study} /></ResizablePanel>
          <ResizableHandle withHandle aria-label="Width of the results" />
          <ResizablePanel defaultSize="36%" minSize="26%"><ResultsPane study={study} onOpen={open} onEdit={() => setAsking(true)} /></ResizablePanel>
        </ResizablePanelGroup>
      </main>
      <footer className="flex h-8 shrink-0 items-center gap-4 border-t bg-card px-4 text-xs whitespace-nowrap text-muted-foreground">
        <span className="mr-auto truncate">Your data stays in this browser. Excel, CSV, TSV and Parquet files open here. You can also drop a file or paste cells.</span>
        {engine === "blood" && (
          <span className="flex gap-3">
            The Blood engine is experimental.
            {BLOOD_LICENCES.map(({ path, title }) => <a key={path} className="hover:underline" href={import.meta.env.BASE_URL + path} target="_blank" rel="noreferrer"><span className="sr-only">Blood: </span>{title}</a>)}
          </span>
        )}
        <a className="hover:underline" href="https://danielepessina.github.io/jaxgsa/">jaxgsa {__JAXGSA_VERSION__}</a>
      </footer>
      {isDragActive && (
        <div className="absolute inset-2 z-50 flex items-center justify-center gap-3 rounded-xl border-2 border-dashed border-primary bg-background/90 text-lg font-medium">
          <Upload aria-hidden /> Drop the table to open it
        </div>
      )}
      <Dialog open={asking} onOpenChange={setAsking}>
        <Suspense>
          {asking && (
            <RunTableDialog
              available={ENGINES[engine].methods}
              onMake={(recipe) => {
                study.startStudy(recipe);
                setAsking(false);
              }}
            />
          )}
        </Suspense>
      </Dialog>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Page />
    </QueryClientProvider>
  );
}
