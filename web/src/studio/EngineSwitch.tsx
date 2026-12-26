/** Two parts, one engine at a time. The colours of the page follow the choice. */

import { Radio } from "@base-ui/react/radio";
import { RadioGroup } from "@base-ui/react/radio-group";
import { useEffect, useState } from "react";
import { load, save } from "@/site/session";
import { ENGINES, type EngineKey } from "./engines";

const isEngine = (key: string | null): key is EngineKey => key !== null && Object.hasOwn(ENGINES, key);

export function useEngine() {
  const [engine, setEngine] = useState<EngineKey>(() => {
    const saved = load("engine");

    // The Rust engine took the place of the Blood engine.
    if (saved === "blood") return "rust";

    return isEngine(saved) ? saved : "jax";
  });

  useEffect(() => {
    document.documentElement.dataset.engine = engine;
    save("engine", engine);
  }, [engine]);

  return [engine, setEngine] as const;
}

export function EngineSwitch({ engine, onChange }: { engine: EngineKey; onChange: (engine: EngineKey) => void }) {
  return (
    <RadioGroup value={engine} onValueChange={(next: EngineKey) => onChange(next)} aria-label="Engine" className="flex h-8 rounded-lg bg-muted p-0.5">
      {Object.entries(ENGINES).map(([key, { title }]) => (
        <Radio.Root
          key={key} value={key}
          className="flex cursor-pointer items-center rounded-md px-3 text-sm font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring data-checked:bg-primary data-checked:text-primary-foreground data-checked:hover:text-primary-foreground"
        >
          {title}
        </Radio.Root>
      ))}
    </RadioGroup>
  );
}
