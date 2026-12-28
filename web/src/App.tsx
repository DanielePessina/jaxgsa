/** The page: the table on the left, its results on the right. It starts without a table. */

import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { CircleHelp, FileSpreadsheet, FolderOpen, Route, TableProperties, Upload } from "lucide-react";
import { useDropzone } from "react-dropzone";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Separator } from "@/components/ui/separator";
import { GitHubLink } from "@/site/GitHubLink";
import { RUST_LICENCES } from "@/site/rustLicences";
import { ThemeToggle } from "@/site/ThemeToggle";
import { EngineSwitch, useEngine } from "@/studio/EngineSwitch";
import { ExampleInfo, TABLE_SIDE } from "@/studio/ExampleInfo";
import { HelpProvider, useHelp } from "@/studio/Help";
import { ENGINES } from "@/studio/engines";
import { EXAMPLES } from "@/studio/examples";
import { METHOD_FACTS } from "@/studio/methodFacts";
import { ResultsPane } from "@/studio/ResultsPane";
import { ExampleMenu, StartPane } from "@/studio/StartPane";
import { TablePane } from "@/studio/TablePane";
import { useStudy, type Study } from "@/studio/useStudy";

const SamplingDesignDialog = lazy(() => import("@/studio/SamplingDesignDialog"));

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

/** The walkthrough. Without a table it loads the first example. A table that is there stays. */
function useTour(study: Study) {
  const [visit, setVisit] = useState(0);
  const [asked, setAsked] = useState(false);
  const { raw, recipe, making, opening } = study;

  useEffect(() => {
    if (!asked || (!raw && !recipe) || making || opening) return;

    // The columns of the table get their place one frame after the table.
    const timer = setTimeout(() => {
      setAsked(false);
      void import("@/studio/tour").then(({ startTour }) => startTour(() => document.getElementById("tour")?.focus()));
    }, 150);

    return () => clearTimeout(timer);
  }, [asked, raw, recipe, making, opening]);

  const start = () => {
    if (!raw && !recipe && !opening) study.loadExample(EXAMPLES[0].id);
    // The grid shows again, also when one method was open.
    setVisit((v) => v + 1);
    setAsked(true);
  };

  return { visit, start };
}

/** The help and the walkthrough stand at the same place, with or without a table. */
function HelpButtons({ onTour }: { onTour: () => void }) {
  const show = useHelp();

  return (
    <span className="flex items-center">
      <Button variant="ghost" title="Help" onClick={() => show("start")}><CircleHelp aria-hidden /> <span className="max-[85rem]:sr-only">Help</span></Button>
      <Button id="tour" variant="ghost" title="Show me around" onClick={onTour}><Route aria-hidden /> <span className="max-[85rem]:sr-only">Show me around</span></Button>
    </span>
  );
}

function Page() {
  const [engine, setEngine] = useEngine();
  const study = useStudy(engine);
  const [asking, setAsking] = useState(false);
  const [about, setAbout] = useState(false);
  const { visit, start } = useTour(study);
  // Behind the panel of the example, the table takes no clicks and no focus.
  const covered = about && study.view.example !== null && !study.opening;

  const startTour = () => {
    setAbout(false);
    start();
  };

  const { getRootProps, getInputProps, open, isDragActive } = useDropzone({
    noClick: true, noKeyboard: true, multiple: false, disabled: asking,
    // The reader names the formats it cannot open, and says what to do instead.
    onDrop: ([file]) => file && study.openFile(file),
  });

  usePastedTable(study.openText);
  const name = study.opening ? `Opening ${study.opening}` : (study.raw?.source ?? (study.recipe ? `${METHOD_FACTS[study.recipe.method].title} sampling design` : ""));
  const blank = !study.raw && !study.recipe;

  return (
    <HelpProvider onTour={startTour}>
    <div {...getRootProps()} className="relative flex h-dvh min-w-4xl flex-col outline-none">
      <header className="flex h-14 shrink-0 items-center gap-4 border-b bg-card px-4 text-foreground">
        <span className="shrink-0 font-semibold">jaxgsa <span className="font-normal text-muted-foreground">studio</span></span>
        <GitHubLink />
        {name && <Separator orientation="vertical" className="my-4" />}
        {name && (
          <span className="flex min-w-[15rem] items-center gap-2 text-sm">
            <FileSpreadsheet aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            {blank ? <span role="status" className="truncate font-medium">{name}</span> : <h1 className="truncate font-medium">{name}</h1>}
            {study.view.example && !study.opening && (
              <>
                <Badge variant="secondary">Example</Badge>
                <ExampleInfo study={study} example={study.view.example} open={about} onOpen={setAbout} />
              </>
            )}
          </span>
        )}
        <span className="ml-auto flex shrink-0 items-center gap-2">
          {/* Without a table, the same three actions stand in the middle of the page. */}
          {!blank && (
            <>
              <ExampleMenu study={study} quiet />
              <Button variant="ghost" title="Generate a sampling design" onClick={() => setAsking(true)}><TableProperties aria-hidden /> <span className="max-[75rem]:sr-only">Generate a sampling design</span></Button>
              <Button variant="outline" title="Open your file" onClick={open}><FolderOpen aria-hidden /> <span className="max-[75rem]:sr-only">Open your file</span></Button>
            </>
          )}
          <HelpButtons onTour={startTour} />
          <EngineSwitch engine={engine} onChange={setEngine} />
          <ThemeToggle />
        </span>
        <input {...getInputProps({ "aria-label": "Table file" })} />
      </header>
      <main className="min-h-0 flex-1">
        {blank ? <StartPane study={study} onOpen={open} onGenerate={() => setAsking(true)} /> : <ResizablePanelGroup orientation="horizontal">
          <ResizablePanel defaultSize="46%" minSize="25%">
            <div id={TABLE_SIDE} className="relative h-full">
              <div inert={covered} className="isolate h-full"><TablePane study={study} /></div>
            </div>
          </ResizablePanel>
          <ResizableHandle withHandle aria-label="Width of the results" />
          <ResizablePanel defaultSize="54%" minSize="34%"><ResultsPane study={study} visit={visit} onOpen={open} onEdit={() => setAsking(true)} onEngine={setEngine} /></ResizablePanel>
        </ResizablePanelGroup>}
      </main>
      <footer className="flex h-8 shrink-0 items-center gap-4 border-t bg-card px-4 text-xs whitespace-nowrap text-muted-foreground">
        <span className="mr-auto truncate">Your data stays in this browser.</span>
        {engine === "rust" && (
          <span className="flex gap-3">
            The Rust engine is experimental.
            {RUST_LICENCES.map(({ path, title }) => <a key={path} className="hover:underline" href={import.meta.env.BASE_URL + path} target="_blank" rel="noreferrer"><span className="sr-only">Rust: </span>{title}</a>)}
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
            <SamplingDesignDialog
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
    </HelpProvider>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Page />
    </QueryClientProvider>
  );
}
