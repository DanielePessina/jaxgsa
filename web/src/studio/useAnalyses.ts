/**
 * Runs every method that fits, each in its own worker. The key of a task holds
 * everything its numbers depend on. When a setting changes, the old tasks lose
 * their place on the page, and TanStack Query stops them. A method that the user
 * turns off loses its place in the same way. What it finished stays until the
 * table changes.
 */

import { useEffect, useMemo, useState } from "react";
import { hashKey, useQueries, useQueryClient } from "@tanstack/react-query";
import PQueue from "p-queue";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { load, save } from "@/site/session";
import { yColumnLabel, type GeneratedDesign, type ResultSlice, type TimedIntervals, type TimedResult } from "@/site/model";
import { EngineStartError } from "@/site/engineStart";
import { ENGINES, MAX_BYTES, MAX_SECONDS, type EngineKey } from "./engines";
import { INTERVALS_ON_CLICK, isMethodKey, METHOD_FACTS, NO_INTERVALS, START_OFF, type MethodKey } from "./methodFacts";
import type { AnalysisJob, Engine } from "./engineApi";
import { createWorkerEngine } from "./workerEngine";
import { timeText } from "./text";
import { TASKS, whyNot, whyNotOutput, type PlanInput, type Sample } from "./plan";

export interface Job extends PlanInput {
  /** Everything the numbers depend on, except the method and the engine. */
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
  /** "none": the method has no interval. "offered": slow, so it waits for a click. "stopped": by the user. */
  status: "none" | "computing" | "done" | "failed" | "offered" | "stopped";
  /** Expected time for one output, in seconds. */
  seconds: number;
  /** The part that is done, 0 to 1. Null when the engine has not said. */
  share: number | null;
  error: string | null;
  /** It takes much longer than expected. */
  late: boolean;
  start: () => void;
  canStop: boolean;
  stop: () => void;
}

export interface MethodState {
  method: MethodKey;
  title: string;
  /**
   * "offered": slow, so it waits for a click. "partly": some outputs are ready, the rest wait.
   * "stopped": by the user. "done": every output has a result or a reason. "failed": none has a result.
   */
  status: "computing" | "done" | "failed" | "offered" | "partly" | "stopped";
  /** Expected time for one output, in seconds. */
  seconds: number;
  /** Outputs with a result, and outputs in total. */
  done: number;
  total: number;
  result: TimedResult | null;
  intervals: IntervalState;
  /** Outputs whose calculation failed, with the reason. The other outputs keep their results. */
  failures: ReadonlyMap<string, string>;
  /** Outputs this method cannot take, with the reason. */
  skipped: ReadonlyMap<string, string>;
  /** It takes much longer than expected. */
  late: boolean;
  /** Compute the output(s) that are waiting. */
  start: () => void;
  /** Repeat only the parts that failed. */
  retry: () => void;
  /** The user started it, or it runs for longer than a moment. */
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

/** Work that starts by itself gets a Stop button when it takes longer. Quick work would only make the button flash. */
const STOP_AFTER_MS = 2000;

/** Work is late after five times its expected time, and never within 20 s. It goes on: the computer may be slow. */
const lateAfter = (seconds: number) => 1000 * Math.max(20, 5 * seconds);

/** The methods that the user turned on or off, kept between visits. */
function loadChoice(): ReadonlyMap<MethodKey, boolean> {
  return new Map((load("methods") ?? "").split(" ").flatMap((text): [MethodKey, boolean][] => {
    const [method, on] = text.split(":");

    return isMethodKey(method) ? [[method, on === "on"]] : [];
  }));
}

const onIn = (picked: ReadonlyMap<MethodKey, boolean>, method: MethodKey) => picked.get(method) ?? !START_OFF.has(method);

/** Leave a core for the page. Every worker also holds its own copy of the table. */
export const queue = new PQueue({ concurrency: Math.min(3, Math.max(1, (navigator.hardwareConcurrency || 4) - 1)) });

/** The result of a method for one output. */
export const sliceOf = (m: MethodState, output: string | undefined): ResultSlice | undefined =>
  m.result?.slices.find((s) => yColumnLabel(s.output, s.time) === output);

const fitsPolynomial = (method: MethodKey) => method === "pce" || method === "shapley";

/** The coefficients of HDMR: of the curves, and of the surfaces. It solves for them, or for the rows when there are fewer. */
const hdmrSizes = (inputs: number) => [5 * inputs, 8 * inputs * (inputs - 1)];

/** Rough time of one fit of the curves and surfaces of HDMR, in seconds. */
function hdmrSeconds(rows: number, inputs: number, engine: EngineKey): number {
  const [curves, surfaces] = hdmrSizes(inputs);
  const all = curves + surfaces;
  const work = rows < surfaces ? 2.4 * surfaces * (rows ** 2 + 3 * rows * curves + 4 * curves ** 2) : (rows + all) * all ** 2;

  return 5e-4 + work / ENGINES[engine].hdmr.speed;
}

/** Memory of one fit of HDMR, in bytes: mostly the matrix that it solves. */
function hdmrBytes(rows: number, inputs: number): number {
  const [curves, surfaces] = hdmrSizes(inputs);
  const matrix = rows < surfaces ? rows * (2 * surfaces + rows) : surfaces * (surfaces + 512);

  return 8 * (matrix + 4 * surfaces * curves + 5 * rows * curves);
}

/** Rough time of the search of VKOGA over 10 widths and 14 ridges, on 10 parts of the rows, in seconds. */
function vkogaSeconds(rows: number, engine: EngineKey): number {
  const { speed, solve } = ENGINES[engine].vkoga;
  const bumps = Math.min(300, rows);

  return (bumps ** 2 * (rows + solve * bumps)) / speed;
}

/** Why an engine cannot take a method for a table of this size, or null. */
export function engineLimit(method: MethodKey, rows: number, inputs: number, seconds: number, engine: EngineKey): string | null {
  const { title, methods, hdmr }: (typeof ENGINES)[EngineKey] = ENGINES[engine];
  const offered: readonly MethodKey[] = methods;

  if (!offered.includes(method)) return `the ${title} engine does not have it`;
  const least = (hdmr.pairRows * inputs * (inputs - 1)) / 2;

  if (method === "hdmr" && rows < least) return `the ${title} engine needs at least ${least.toLocaleString("en")} rows for ${inputs} inputs. There are ${rows.toLocaleString("en")}`;

  if (method === "hdmr" && hdmrBytes(rows, inputs) > MAX_BYTES) return `it fits a surface for each pair of inputs, and that would take about ${(hdmrBytes(rows, inputs) / 1e9).toFixed(1)} GB of memory for ${inputs} inputs and ${rows.toLocaleString("en")} rows`;

  if (method === "hdmr" && seconds > MAX_SECONDS) return `it fits a surface for each pair of inputs, and that would take about ${timeText(seconds)} for ${inputs} inputs`;

  if (method === "vkoga" && seconds > MAX_SECONDS) return `it tries 140 fits on 10 parts of the rows, and that would take about ${timeText(seconds)} for ${rows.toLocaleString("en")} rows`;

  if (method === "hsic" && seconds > MAX_SECONDS) return `it compares all pairs of rows, and that would take about ${timeText(seconds)} for ${rows.toLocaleString("en")} rows`;

  return null;
}

/** Rough time of one method on one output, in seconds. Measured on an Apple M1 Pro (see docs/STUDIO.md). */
export function expectedSeconds(method: MethodKey, rows: number, inputs: number, order: number, engine: EngineKey): number {
  if (fitsPolynomial(method)) {
    // The fit solves a least-squares problem with one unknown per term of the polynomial.
    const terms = polynomialTerms(rows, inputs, order);

    return 0.1 + (rows * terms ** 2 + terms ** 3) / ENGINES[engine].fitSpeed;
  }

  if (method === "hdmr") return 0.02 + hdmrSeconds(rows, inputs, engine);

  if (method === "vkoga") return 0.1 + vkogaSeconds(rows, engine);

  if (method === "hsic") {
    const { row, pair } = ENGINES[engine].hsic;

    return 0.02 + inputs * rows * (row + pair * rows);
  }

  return 0.02 + (method === "borgonovo" ? 1.3e-6 : method === "optimal_transport" || method === "rank" ? 5e-7 : 2e-7) * rows * inputs;
}

/** Rough time of the intervals of one method on one output, in seconds. */
function expectedIntervalSeconds(method: MethodKey, rows: number, inputs: number, order: number, engine: EngineKey, resamples: number): number {
  const { refitSpeed, drawCost } = ENGINES[engine];

  if (fitsPolynomial(method)) {
    const terms = polynomialTerms(rows, inputs, order);

    // Every resample adds up the products of the terms over the rows. Then it factors them and adds the ridge.
    return 0.1 + resamples * (2e-4 + ((rows * terms ** 2) / 2 + 1.5 * terms ** 3) / refitSpeed);
  }

  if (method === "hdmr") return 0.02 + resamples * hdmrSeconds(rows, inputs, engine);

  if (method === "vkoga") {
    const search = vkogaSeconds(rows, engine);

    // The search runs once. A resample is one fit, and its indices.
    return search + resamples * (search / 100 + 0.005 + 0.001 * inputs);
  }

  return 0.02 + resamples * rows * inputs * (method === "borgonovo" || method === "pawn" || method === "optimal_transport" || method === "rank" ? drawCost[method] : drawCost.design);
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

/** The same map when the key is not there, so that nothing draws again. */
export const without = <T,>(map: ReadonlyMap<string, T>, key: string): ReadonlyMap<string, T> => (map.has(key) ? new Map([...map].filter(([other]) => other !== key)) : map);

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
      weakDraws: drawn.reduce((sum, d) => sum + d.weakDraws, 0),
      outputs: slices.filter((s) => found.has(yColumnLabel(s.output, s.time))).length,
    },
    failed: parts.flatMap((p) => p.failed ?? []),
    milliseconds: parts.reduce((sum, p) => sum + p.milliseconds, 0),
    notes: unique(parts.flatMap((p) => p.notes)),
    warnings: unique(parts.flatMap((p) => p.warnings ?? [])),
    settings: given ? { ...first.settings, rows } : first.settings,
  };
}

/** The first query that could not load its engine, if any. */
function startFailure(queries: readonly { error: Error | null; isFetching: boolean }[], draws: readonly { error: Error | null; isFetching: boolean }[]): EngineStartError | null {
  for (const query of [...queries, ...draws]) {
    if (!query.isFetching && query.error instanceof EngineStartError) return query.error;
  }

  return null;
}

/** The reason kept on a method or its intervals. The engine message stands once, above the results. */
export const queryReason = (error: Error) => (error instanceof EngineStartError ? "the engine did not start" : error.message);

/**
 * Finished work stays as long as its table and its settings, also while its method is off. Then it goes.
 * Call it after the hooks that show the work: they let go of the old work first.
 */
export function useCleanup(job: Job | null): void {
  const client = useQueryClient();

  useEffect(() => {
    if (!job) return;

    client.removeQueries({
      type: "inactive",
      predicate: ({ queryKey: [kind, key, , resamples] }) =>
        (kind === "analysis" || kind === "intervals" || kind === "joint") && (key !== job.key || (kind === "intervals" && resamples !== job.resamples)),
    });
  }, [client, job]);
}

/** `shown` is the label of the output on screen. Its results come first. */
export function useAnalyses(engine: EngineKey, job: Job | null, shown: string | null) {
  const client = useQueryClient();
  /** What the user started or stopped, for the current key only: a method, or the intervals of one. */
  const [choices, setChoices] = useState<{ key: string; work: ReadonlyMap<string, "started" | "stopped"> }>({ key: "", work: new Map() });
  /** How far the intervals are, by the key of their task. */
  const [shares, setShares] = useState<ReadonlyMap<string, number>>(new Map());
  /** Running work that takes a while, by the key of its task. */
  const [marks, setMarks] = useState<ReadonlyMap<string, "long" | "late">>(new Map());
  /** The methods that the user turned on or off. */
  const [picked, setPicked] = useState(loadChoice);
  const isOn = (method: MethodKey) => onIn(picked, method);
  const runKey = `${engine} ${job?.key}`;
  const choice = (work: string) => (choices.key === runKey ? choices.work.get(work) : undefined);

  const choose = (work: string, what: "started" | "stopped") =>
    setChoices((c) => ({ key: runKey, work: new Map(c.key === runKey ? c.work : []).set(work, what) }));

  useEffect(() => save("methods", [...picked].map(([method, on]) => `${method}:${on ? "on" : "off"}`).join(" ")), [picked]);

  /** Wait for a place, run one worker, and mark the work while it takes a while. */
  const inWorker = async <T,>(queryKey: readonly unknown[], signal: AbortSignal, priority: number, seconds: number, run: (worker: Engine) => Promise<T>): Promise<T> => {
    await pause(EDIT_DELAY_MS, signal);
    const id = hashKey(queryKey);

    return queue.add(
      async () => {
        const worker = createWorkerEngine(engine);
        signal.addEventListener("abort", worker.cancel);
        const mark = (as: "long" | "late") => setMarks((m) => new Map(m).set(id, as));
        const timers = [setTimeout(mark, STOP_AFTER_MS, "long"), setTimeout(mark, lateAfter(seconds), "late")];

        try {
          return await run(worker);
        } finally {
          for (const t of timers) clearTimeout(t);

          setMarks((m) => without(m, id));
          setShares((s) => without(s, id));
        }
      },
      { signal, id, priority },
    );
  };

  const plan = useMemo(() => {
    const left = new Map<MethodKey, string>();

    if (!job) return { tasks: [], left };

    const tasks = TASKS.flatMap((group) => {
      const methods = group.filter((m) => {
        const seconds = expectedSeconds(m, job.sample.ids.length, job.problem.names.length, job.order, engine);

        const reason = whyNot(m, job) ?? engineLimit(m, job.sample.ids.length, job.problem.names.length, seconds, engine);

        if (reason) left.set(m, reason);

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
      const together = methods[0] === "hdmr" || (ENGINES[engine].sharesFit && fitsPolynomial(methods[0]));

      const drawSeconds = expectedIntervalSeconds(methods[0], sample.ids.length, job.problem.names.length, job.order, engine, job.resamples);

      return [{ methods, own, sample, skipped, columns, seconds, together, drawSeconds }];
    });

    return { tasks, left };
  }, [job, engine]);

  // PCE and Shapley share one task. It stays the same task when only one of them is on, so the other loses nothing.
  const tasks = plan.tasks.filter((task) => task.methods.some(isOn));

  const jobOf = (work: Job, task: (typeof plan.tasks)[number], columns: Sample["columns"]): AnalysisJob => ({
    problem: work.problem,
    design: task.own ? work.design : null,
    x: task.sample.x,
    y: { columns, rowCount: task.sample.ids.length, label: "" },
    methods: [...task.methods],
    order: work.order,
  });

  /** The parts of a task that must run now. A stopped task keeps the parts that are ready. */
  const cut = (task: (typeof plan.tasks)[number], t: number, work: string, seconds: number, together: boolean, key: readonly unknown[], onClick = false) => {
    const chosen = choice(work);

    if (!job || ((onClick || seconds > MAX_AUTO_SECONDS) && chosen === undefined)) return [];
    const auto = seconds * (together ? 1 : task.columns.length) <= MAX_AUTO_TOTAL_SECONDS;

    return (together ? [task.columns] : chunks(task.columns)).flatMap((columns, i) => {
      const onScreen = columns.some((c) => yColumnLabel(c.output, c.time) === shown);
      const queryKey = [...key, task.methods, i];
      const wanted = chosen === "stopped" ? client.getQueryData(queryKey) !== undefined : onScreen || auto || chosen === "started";

      return wanted ? [{ t, columns, task, job, onScreen, asked: chosen === "started", queryKey, seconds: seconds * (together ? 1 : columns.length) }] : [];
    });
  };

  const parts = tasks.flatMap((task, t) => cut(task, t, task.methods[0], task.seconds, task.together, ["analysis", job?.key, engine]));

  const queries = useQueries({
    queries: parts.map(({ queryKey, columns, task, job: work, onScreen, seconds }) => ({
      queryKey,
      gcTime: Infinity,
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        inWorker(queryKey, signal, onScreen ? 3 : 2, seconds, async (worker) => {
          const results: TimedResult[] = [];

          if (!(await worker.run(jobOf(work, task, columns), () => {}, (r) => results.push(r)))) throw new Error("Stopped.");

          return results;
        }),
    })),
  });

  // The intervals start when the results that start by themselves are there. A late one does not hold them up.
  const resultsWait = parts.some((p, i) => !p.asked && queries[i].isPending && marks.get(hashKey(p.queryKey)) !== "late");

  const drawParts = tasks.flatMap((task, t) =>
    NO_INTERVALS.has(task.methods[0])
      ? []
      : cut(task, t, `${task.methods[0]} intervals`, task.drawSeconds, task.methods[0] === "hdmr" || fitsPolynomial(task.methods[0]), ["intervals", job?.key, engine, job?.resamples], INTERVALS_ON_CLICK.has(task.methods[0])),
  );

  const draws = useQueries({
    queries: drawParts.map(({ t, queryKey, columns, task, job: work, onScreen, seconds }) => ({
      queryKey,
      gcTime: Infinity,
      enabled: !resultsWait && queries.some((q, i) => parts[i].t === t && q.data !== undefined),
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        inWorker(queryKey, signal, onScreen ? 1 : 0, seconds, async (worker) => {
          const id = hashKey(queryKey);
          const found = await worker.intervals(jobOf(work, task, columns), work.resamples, (share) => setShares((s) => new Map(s).set(id, share)));

          if (!found) throw new Error("Stopped.");

          return found;
        }),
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

  /** The marks of the parts of a task that still run. */
  const marksOf = (list: typeof parts, t: number) => list.flatMap((p) => (p.t === t ? (marks.get(hashKey(p.queryKey)) ?? []) : []));

  /** The intervals of a task for the output on screen. */
  const intervalState = (task: (typeof plan.tasks)[number], t: number): IntervalState => {
    const [method] = task.methods;
    const work = `${method} intervals`;
    const mine = draws.filter((_, i) => drawParts[i].t === t);
    const at = drawParts.findIndex((p) => p.t === t && p.columns.some((c) => yColumnLabel(c.output, c.time) === shown));
    const query = at < 0 ? null : draws[at];
    const error = query?.error ? queryReason(query.error) : (query?.data?.failed.find((f) => f.output === shown)?.reason ?? null);
    const failed = mine.filter((q) => q.isError || (q.data?.failed.length ?? 0) > 0);
    const running = marksOf(drawParts, t);

    return {
      status: NO_INTERVALS.has(method) ? "none" : query?.isFetching ? "computing" : error !== null ? "failed" : query?.data ? "done" : query ? "computing" : choice(work) === "stopped" ? "stopped" : "offered",
      seconds: task.drawSeconds,
      share: at < 0 ? null : (shares.get(hashKey(drawParts[at].queryKey)) ?? null),
      error,
      late: running.includes("late"),
      start: () => {
        if (error !== null) for (const q of failed) void q.refetch();
        else choose(work, "started");
      },
      canStop: mine.some((q) => q.isPending || q.isFetching) && (choice(work) === "started" || running.length > 0),
      stop: () => choose(work, "stopped"),
    };
  };

  const methods = tasks.flatMap((task, t) => {
    const drawn = draws.flatMap((q, i) => (drawParts[i].t === t && q.data ? [q.data] : []));
    const intervals = intervalState(task, t);
    const own = parts.flatMap((p, i) => (p.t === t ? [{ ...p, query: queries[i] }] : []));
    const pending = own.some((p) => p.query.isPending || p.query.isFetching);
    const running = marksOf(parts, t);

    return task.methods.filter(isOn).map((method): MethodState => {
      const ready = own.flatMap((p) => p.query.data?.find((r) => r.method === method) ?? []);
      const done = ready.reduce((n, r) => n + r.slices.length, 0);

      // A part fails as a whole when its worker stops. Otherwise the engine names the outputs.
      const failures = new Map([
        ...own.flatMap((p) => {
          const error = p.query.error;

          return error ? p.columns.map((c): [string, string] => [yColumnLabel(c.output, c.time), queryReason(error)]) : [];
        }),
        ...ready.flatMap((r) => (r.failed ?? []).map((f): [string, string] => [f.output, f.reason])),
      ]);

      const settled = done + failures.size === task.columns.length;

      return {
        method, done, total: task.columns.length,
        title: METHOD_FACTS[method].title,
        seconds: task.seconds,
        status: pending ? "computing" : settled ? (done > 0 || failures.size === 0 ? "done" : "failed") : choice(task.methods[0]) === "stopped" ? "stopped" : own.length === 0 ? "offered" : "partly",
        result: merge(ready, drawn, task.sample.ids.length, !task.own),
        intervals, failures,
        skipped: task.skipped,
        late: running.includes("late"),
        start: () => choose(task.methods[0], "started"),
        retry: () => {
          for (const p of own) if (p.query.isError || p.query.data?.some((r) => (r.failed ?? []).length > 0)) void p.query.refetch();
        },
        canStop: pending && (choice(task.methods[0]) === "started" || running.length > 0),
        stop: () => choose(task.methods[0], "stopped"),
      };
    });
  });

  const retryStart = () => {
    for (const query of [...queries, ...draws]) if (query.error instanceof EngineStartError) void query.refetch();
  };

  /** Turn a method on or off. One that was stopped starts again when it comes back. */
  const toggle = (method: MethodKey) => {
    const task = plan.tasks.find((t) => t.methods.includes(method));
    setPicked((p) => new Map(p).set(method, !onIn(p, method)));

    if (task && isOn(method) && !task.methods.some((m) => m !== method && isOn(m))) {
      setChoices((c) => ({ ...c, work: new Map([...c.work].filter(([work, what]) => what === "started" || work.split(" ")[0] !== task.methods[0])) }));
    }
  };

  return { methods, isOn, toggle, left: plan.left, startError: startFailure(queries, draws), retryStart };
}
