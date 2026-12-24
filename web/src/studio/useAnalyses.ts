/**
 * Runs every method that fits, each in its own worker. The key of a task holds
 * everything its numbers depend on. When a setting changes, the old tasks lose
 * their place on the page, and TanStack Query stops them.
 */

import { useEffect, useMemo, useState } from "react";
import { hashKey, useQueries } from "@tanstack/react-query";
import PQueue from "p-queue";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { yColumnLabel, type GeneratedDesign, type TimedIntervals, type TimedResult } from "@/site/model";
import { ENGINES, type EngineKey } from "./engines";
import { METHOD_FACTS, type MethodKey } from "./methodFacts";
import { createWorkerEngine } from "./workerEngine";
import { TASKS, whyNot, whyNotOutput, type PlanInput, type Sample } from "./plan";

export interface Job extends PlanInput {
  /** Everything the numbers depend on, except the method. */
  key: string;
  problem: ProblemSpec;
  design: GeneratedDesign | null;
  /** All runs of a complete design, for its own method. */
  all: Sample | null;
  order: number;
  /** Resamples behind every interval. */
  resamples: number;
}

/** The intervals of a method for the output on screen. They follow the result and never hold it up. */
export interface IntervalState {
  /** "none": the method has no interval. "offered": slow, so it waits for a click. */
  status: "none" | "computing" | "done" | "failed" | "offered";
  /** Expected time for one output, in seconds. */
  seconds: number;
  /** The part that is done, 0 to 1. Null when the engine has not said. */
  share: number | null;
  error: string | null;
  start: () => void;
  canStop: boolean;
  stop: () => void;
}

export interface MethodState {
  method: MethodKey;
  title: string;
  /** "offered": slow, so it waits for a click. "partly": some outputs are ready, the rest wait. */
  status: "computing" | "done" | "failed" | "offered" | "partly";
  /** Expected time for one output, in seconds. */
  seconds: number;
  /** Outputs with a result, and outputs in total. */
  done: number;
  total: number;
  result: TimedResult | null;
  intervals: IntervalState;
  error: string | null;
  /** Outputs this method cannot take, with the reason. */
  skipped: ReadonlyMap<string, string>;
  start: () => void;
  /** The user started this method, so the user can stop it. */
  canStop: boolean;
  stop: () => void;
}

/** A wide table is cut into at most this many parts, so the output on screen can go first. */
const MAX_PARTS = 24;

/** Wait for the end of an edit before computing. */
const EDIT_DELAY_MS = 250;

/** A method that is expected to take longer for one output waits for a click. */
const MAX_AUTO_SECONDS = 5;

/** When all outputs together take longer, only the one on screen starts by itself. */
const MAX_AUTO_TOTAL_SECONDS = 60;

/** Leave a core for the page. Every worker also holds its own copy of the table. */
const queue = new PQueue({ concurrency: Math.min(3, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)) });

/** Rough time of one method on one output, in seconds. Measured on an Apple M1 Pro (see docs/STUDIO.md). */
export function expectedSeconds(method: MethodKey, rows: number, inputs: number, order: number, engine: EngineKey): number {
  if (method === "pce" || method === "shapley") {
    // The fit solves a least-squares problem with one unknown per term of the polynomial.
    const terms = polynomialTerms(rows, inputs, order);

    return 0.1 + (rows * terms ** 2 + terms ** 3) / ENGINES[engine].fitSpeed;
  }

  return 0.02 + (method === "borgonovo" ? 1.3e-6 : 2e-7) * rows * inputs;
}

/** Rough time of the intervals of one method on one output, in seconds. */
export function expectedIntervalSeconds(method: MethodKey, rows: number, inputs: number, order: number, engine: EngineKey, resamples: number): number {
  const { refitSpeed, drawCost } = ENGINES[engine];

  if (method === "pce" || method === "shapley") {
    const terms = polynomialTerms(rows, inputs, order);

    // Every resample adds up the products of the terms over the rows, then solves for them.
    return 0.1 + resamples * (2e-4 + ((rows * terms ** 2) / 3 + terms ** 3 / 6) / refitSpeed);
  }

  return 0.02 + resamples * rows * inputs * (method === "borgonovo" || method === "pawn" ? drawCost[method] : drawCost.design);
}

/** Terms of the polynomial that is really fitted: at most one per two rows, as in the fit itself. */
function polynomialTerms(rows: number, inputs: number, order: number): number {
  let terms = 1 + inputs;

  for (let p = 2, next = terms; p <= order; p++) {
    next = (next * (inputs + p)) / p;

    if (next > rows / 2) break;
    terms = next;
  }

  return terms;
}

const pause = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(signal.reason);
    });
  });

const chunks = <T,>(list: T[]): T[][] => {
  const size = Math.ceil(list.length / MAX_PARTS) || 1;

  return Array.from({ length: Math.ceil(list.length / size) }, (_, i) => list.slice(i * size, (i + 1) * size));
};

const unique = (list: string[]) => [...new Set(list)];

/** One result from the parts that are ready, in the order of the outputs, with the intervals that are ready. */
function merge(parts: TimedResult[], drawn: TimedIntervals[], rows: number, given: boolean): TimedResult | null {
  const [first] = parts;

  if (!first) return null;
  const found = new Map(drawn.flatMap((d) => d.slices.map((s) => [yColumnLabel(s.output, s.time), s.conf])));

  const slices = parts.flatMap((p) => p.slices).map((s) => {
    const conf = found.get(yColumnLabel(s.output, s.time));

    return conf ? { ...s, columns: s.columns.map((c) => ({ ...c, ...conf[c.key] })) } : s;
  });

  return {
    ...first,
    slices,
    intervals: drawn[0] && {
      level: drawn[0].level, resamples: drawn[0].resamples, seed: drawn[0].seed,
      milliseconds: drawn.reduce((sum, d) => sum + d.milliseconds, 0),
      droppedDraws: drawn.reduce((sum, d) => sum + d.droppedDraws, 0),
      outputs: slices.filter((s) => found.has(yColumnLabel(s.output, s.time))).length,
    },
    milliseconds: parts.reduce((sum, p) => sum + p.milliseconds, 0),
    notes: unique(parts.flatMap((p) => p.notes)),
    warnings: unique(parts.flatMap((p) => p.warnings ?? [])),
    settings: given ? { ...first.settings, rows } : first.settings,
  };
}

/** `shown` is the label of the output on screen. Its results come first. */
export function useAnalyses(engine: EngineKey, job: Job | null, shown: string | null) {
  /** Slow work the user started, for the current key only: a method, or the intervals of one. */
  const [started, setStarted] = useState<{ key: string; work: string[] }>({ key: "", work: [] });
  /** How far the intervals are, by the key of their task. */
  const [shares, setShares] = useState<ReadonlyMap<string, number>>(new Map());
  const isStarted = (work: string) => started.key === job?.key && started.work.includes(work);
  const start = (work: string) => setStarted((s) => ({ key: job?.key ?? "", work: [...(s.key === job?.key ? s.work : []), work] }));
  const stop = (work: string) => setStarted((s) => ({ ...s, work: s.work.filter((w) => w !== work) }));

  const plan = useMemo(() => {
    if (!job) return { tasks: [], left: [] };
    const left: { method: MethodKey; reason: string }[] = [];
    const available: readonly MethodKey[] = ENGINES[engine].methods;

    const tasks = TASKS.flatMap((group) => {
      const methods = group.filter((m) => {
        const reason = whyNot(m, job) ?? (available.includes(m) ? null : `the ${ENGINES[engine].title} engine does not have it`);

        // Methods that need another run table are no surprise. They are not listed one by one.
        if (reason && (!METHOD_FACTS[m].ownRuns || job.design?.method === m)) left.push({ method: m, reason });

        return reason === null;
      });

      if (methods.length === 0) return [];
      const own = METHOD_FACTS[methods[0]].ownRuns;
      const sample = own && job.all ? job.all : job.sample;

      const skipped = new Map(
        sample.columns.flatMap((c): [string, string][] => {
          const reason = whyNotOutput(methods[0], c);

          return reason ? [[yColumnLabel(c.output, c.time), reason]] : [];
        }),
      );

      const columns = sample.columns.filter((c) => !skipped.has(yColumnLabel(c.output, c.time)));
      const seconds = expectedSeconds(methods[0], sample.ids.length, job.problem.names.length, job.order, engine);
      const together = ENGINES[engine].sharesFit && (methods[0] === "pce" || methods[0] === "shapley");

      const drawSeconds = expectedIntervalSeconds(methods[0], sample.ids.length, job.problem.names.length, job.order, engine, job.resamples);

      return [{ methods, own, sample, skipped, columns, seconds, together, drawSeconds }];
    });

    return { tasks, left };
  }, [job, engine]);

  const parts = plan.tasks.flatMap((task, t) => {
    const asked = isStarted(task.methods[0]);

    if (!job || (task.seconds > MAX_AUTO_SECONDS && !asked)) return [];
    const auto = task.seconds * (task.together ? 1 : task.columns.length) <= MAX_AUTO_TOTAL_SECONDS;

    return (task.together ? [task.columns] : chunks(task.columns)).flatMap((columns, i) => {
      const onScreen = columns.some((c) => yColumnLabel(c.output, c.time) === shown);

      return onScreen || auto || asked ? [{ t, columns, task, job, onScreen, asked, queryKey: ["analysis", job.key, task.methods, i] }] : [];
    });
  });

  const queries = useQueries({
    queries: parts.map(({ queryKey, columns, task, job: work, onScreen }) => ({
      queryKey,
      queryFn: async ({ signal }: { signal: AbortSignal }) => {
        await pause(EDIT_DELAY_MS, signal);

        return queue.add(
          async () => {
            const worker = createWorkerEngine(engine);
            const results: TimedResult[] = [];
            signal.addEventListener("abort", worker.cancel);

            const finished = await worker.run(
              {
                problem: work.problem,
                design: task.own ? work.design : null,
                x: task.sample.x,
                y: { columns, rowCount: task.sample.ids.length, label: "" },
                methods: [...task.methods],
                order: work.order,
              },
              () => {},
              (r) => results.push(r),
            );

            if (!finished) throw new Error("Stopped.");

            return results;
          },
          { signal, id: hashKey(queryKey), priority: onScreen ? 3 : 2 },
        );
      },
    })),
  });

  // The intervals start when the results that start by themselves are there.
  const resultsWait = parts.some((p, i) => !p.asked && queries[i].isPending);

  const drawParts = plan.tasks.flatMap((task, t) => {
    const [method] = task.methods;
    const asked = isStarted(`${method} intervals`);

    if (!job || method === "efast" || (task.drawSeconds > MAX_AUTO_SECONDS && !asked)) return [];
    const together = method === "pce" || method === "shapley";
    const auto = task.drawSeconds * (together ? 1 : task.columns.length) <= MAX_AUTO_TOTAL_SECONDS;

    return (together ? [task.columns] : chunks(task.columns)).flatMap((columns, i) => {
      const onScreen = columns.some((c) => yColumnLabel(c.output, c.time) === shown);

      return onScreen || auto || asked ? [{ t, columns, task, job, onScreen, queryKey: ["intervals", job.key, job.resamples, task.methods, i] }] : [];
    });
  });

  const draws = useQueries({
    queries: drawParts.map(({ t, queryKey, columns, task, job: work, onScreen }) => ({
      queryKey,
      enabled: !resultsWait && queries.some((q, i) => parts[i].t === t && q.data !== undefined),
      queryFn: async ({ signal }: { signal: AbortSignal }) => {
        await pause(EDIT_DELAY_MS, signal);

        return queue.add(
          async () => {
            const worker = createWorkerEngine(engine);
            const id = hashKey(queryKey);
            signal.addEventListener("abort", worker.cancel);

            const found = await worker.intervals(
              {
                problem: work.problem,
                design: task.own ? work.design : null,
                x: task.sample.x,
                y: { columns, rowCount: task.sample.ids.length, label: "" },
                methods: [...task.methods],
                order: work.order,
              },
              work.resamples,
              (share) => setShares((s) => new Map(s).set(id, share)),
            );

            if (!found) throw new Error("Stopped.");

            return found;
          },
          { signal, id: hashKey(queryKey), priority: onScreen ? 1 : 0 },
        );
      },
    })),
  });

  // Another output on screen: move its waiting parts to the front.
  const front = parts.filter((p) => p.onScreen).map((p) => hashKey(p.queryKey)).join("\n");

  useEffect(() => {
    for (const id of front.split("\n")) {
      try {
        queue.setPriority(id, 3);
      } catch {
        // It is running or done, so it has no place in the queue.
      }
    }
  }, [front]);

  /** The intervals of a task for the output on screen. */
  const intervalState = (task: (typeof plan.tasks)[number], t: number): IntervalState => {
    const [method] = task.methods;
    const work = `${method} intervals`;
    const mine = draws.filter((_, i) => drawParts[i].t === t);
    const at = drawParts.findIndex((p) => p.t === t && p.columns.some((c) => yColumnLabel(c.output, c.time) === shown));
    const query = at < 0 ? null : draws[at];
    const failed = mine.filter((q) => q.isError);

    return {
      status: method === "efast" ? "none" : !query ? "offered" : query.data ? "done" : query.isError ? "failed" : "computing",
      seconds: task.drawSeconds,
      share: at < 0 ? null : (shares.get(hashKey(drawParts[at].queryKey)) ?? null),
      error: query?.error?.message ?? null,
      start: () => {
        if (failed.length > 0) for (const q of failed) void q.refetch();
        else start(work);
      },
      canStop: isStarted(work) && mine.some((q) => q.isPending),
      stop: () => stop(work),
    };
  };

  const methods = plan.tasks.flatMap((task, t) => {
    const drawn = draws.flatMap((q, i) => (drawParts[i].t === t && q.data ? [q.data] : []));
    const intervals = intervalState(task, t);
    const mine = queries.filter((_, i) => parts[i].t === t);
    const failure = mine.find((q) => q.isError)?.error;

    return task.methods.map((method): MethodState => {
      const ready = mine.flatMap((q) => q.data?.find((r) => r.method === method) ?? []);
      const done = ready.reduce((n, r) => n + r.slices.length, 0);
      const finished = done === task.columns.length;

      return {
        method, done, total: task.columns.length,
        title: METHOD_FACTS[method].title,
        seconds: task.seconds,
        status: finished ? "done" : failure ? "failed" : mine.length === 0 ? "offered" : mine.some((q) => q.isPending) ? "computing" : "partly",
        result: merge(ready, drawn, task.sample.ids.length, !task.own),
        intervals,
        error: finished ? null : (failure?.message ?? null),
        skipped: task.skipped,
        start: () => {
          if (failure) for (const q of mine) void q.refetch();
          else start(task.methods[0]);
        },
        canStop: isStarted(task.methods[0]) && !finished && !failure,
        stop: () => stop(task.methods[0]),
      };
    });
  });

  return { methods, left: plan.left };
}
