/** Layout drafts, for the choice of a layout only. Open `/layouts.html?layout=a`. Not part of the build. */

import { createRoot } from "react-dom/client";
import "@fontsource/geist-sans/400.css";
import "@fontsource/geist-sans/500.css";
import "@fontsource/geist-sans/600.css";
import "@/index.css";
import "./layouts.css";
import { TooltipProvider } from "@/components/ui/tooltip";
import { LayoutA } from "./A";
import { LayoutB } from "./B";
import { LayoutC } from "./C";
import { useExample } from "./shared";

const LAYOUTS = { a: LayoutA, b: LayoutB, c: LayoutC };

const wanted = new URLSearchParams(location.search).get("layout");

const Layout = LAYOUTS[wanted === "b" || wanted === "c" ? wanted : "a"];

document.documentElement.classList.toggle("dark", matchMedia("(prefers-color-scheme: dark)").matches);

function Page() {
  return <Layout study={useExample()} />;
}

const root = document.getElementById("root");

if (root) createRoot(root).render(<TooltipProvider><Page /></TooltipProvider>);
