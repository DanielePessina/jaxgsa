import type { EngineKey } from "@/studio/engines";

/** An engine module could not start. The table and any results stay. */
export class EngineStartError extends Error {
  readonly engine: EngineKey;
  readonly reason: string;
  readonly webAssembly: boolean;

  constructor(engine: EngineKey, reason: string, webAssembly: boolean) {
    super(engine === "blood" ? "The Blood engine could not start in this browser." : "The engine could not start in this browser.");
    this.name = "EngineStartError";
    this.engine = engine;
    this.reason = reason;
    this.webAssembly = webAssembly;
  }
}
