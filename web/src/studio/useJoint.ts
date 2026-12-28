/**
 * Optimal transport of several outputs together. Every number needs a solver, so
 * nothing here starts by itself: one click computes the indices, and another one
 * their intervals. A change of the table, the output or the engine waits for a new click.
 */

import { useState } from "react";
import { hashKey, useQueries, useQueryClient } from "@tanstack/react-query";
import type { JointIntervals, JointResult, YColumn } from "@/site/model";
import type { JointJob } from "./engineApi";
import { ENGINES, type EngineKey } from "./engines";
import { queryReason, queue, without, type Job } from "./useAnalyses";
import { createWorkerEngine } from "./workerEngine";

/** Every resample costs as much as the indices. So there are fewer than for one output, and the page says so. */
export const JOINT_RESAMPLES = 200;

/** Work that is expected to take longer is not offered. */
export const MAX_JOINT_SECONDS = 600;

/** One click of work: the indices or the intervals. */
export interface JointWork {
  /** "long": it would take too long, so it is not offered. */
  status: "offered" | "long" | "computing" | "done" | "failed";
  seconds: number;
  /** The part that is done, 0 to 1. Null when the engine has not said. */
  share: number | null;
  error: string | null;
  start: () => void;
  stop: () => void;
}

export interface JointColumn {
  title: string;
  result: JointResult | null;
  drawn: JointIntervals | null;
  indices: JointWork;
  intervals: JointWork;
}

/** Rough time of the indices of `inputs` inputs, in seconds, `times` times over. Measured on an Apple M1 Pro (see docs/STUDIO.md). */
function expectedSeconds(engine: EngineKey, rows: number, inputs: number, times: number): number {
  const { cost, doubles } = ENGINES[engine].joint;

  return 0.02 + times * inputs * cost * rows ** 2 * (1 + rows / doubles);
}

/** The groups of outputs that mean something for this table. */
function groupsOf(columns: YColumn[], shown: YColumn) {
  const names = new Set(columns.map((c) => c.output));
  const times = columns.filter((c) => c.output === shown.output);
  const together = names.size === 2 ? "Both outputs" : `All ${names.size} outputs`;

  return [
    ...(times.length > 1 ? [{ title: `${shown.output}, all ${times.length} times`, columns: times }] : []),
    ...(names.size > 1 ? [{ title: columns.length > names.size ? `${together}, all times` : together, columns }] : []),
  ];
}

export function useJoint(engine: EngineKey, job: Job | null, shown: YColumn | null): JointColumn[] {
  const client = useQueryClient();
  /** The work that the user asked for, by the key of its query. */
  const [asked, setAsked] = useState<ReadonlySet<string>>(new Set());
  const [shares, setShares] = useState<ReadonlyMap<string, number>>(new Map());

  const groups = job && shown ? groupsOf(job.sample.columns, shown) : [];

  const parts = groups.flatMap(({ title, columns }) => {
    const seconds = (inputs: number, times: number) => expectedSeconds(engine, job?.sample.ids.length ?? 0, inputs, times);
    const key = ["joint", job?.key, engine, title];
    const D = job?.problem.names.length ?? 0;

    return [
      // The noise floor is one more input.
      { queryKey: [...key, "indices"], columns, resamples: 0, seconds: seconds(D + 1, 1) },
      { queryKey: [...key, "intervals"], columns, resamples: JOINT_RESAMPLES, seconds: seconds(D, JOINT_RESAMPLES) },
    ];
  });

  const queries = useQueries({
    queries: parts.map(({ queryKey, columns, resamples }) => ({
      queryKey,
      gcTime: Infinity,
      enabled: job !== null && asked.has(hashKey(queryKey)),
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        queue.add(async (): Promise<{ result?: JointResult; drawn?: JointIntervals }> => {
          if (!job) throw new Error("Stopped.");
          const worker = createWorkerEngine(engine);
          signal.addEventListener("abort", worker.cancel);
          const id = hashKey(queryKey);
          setShares((s) => without(s, id));
          const work: JointJob = { problem: job.problem, x: job.sample.x, ys: columns.map((c) => c.values) };

          const found = resamples > 0
            ? { drawn: await worker.jointIntervals(work, resamples, (share) => setShares((s) => new Map(s).set(id, share))) ?? undefined }
            : { result: await worker.joint(work) ?? undefined };

          if (!found.drawn && !found.result) throw new Error("Stopped.");

          return found;
        }, { signal, priority: 3 }),
    })),
  });

  const workOf = (at: number): JointWork => {
    const { queryKey, seconds } = parts[at];
    const query = queries[at];
    const id = hashKey(queryKey);
    const on = asked.has(id);

    return {
      status: query.data ? "done" : on && query.isFetching ? "computing" : on && query.isError ? "failed" : on ? "computing" : seconds > MAX_JOINT_SECONDS ? "long" : "offered",
      seconds,
      share: shares.get(id) ?? null,
      error: query.error ? queryReason(query.error) : null,
      start: () => {
        if (on && query.isError) void query.refetch();
        else setAsked((a) => new Set(a).add(id));
      },
      stop: () => {
        setAsked((a) => new Set([...a].filter((other) => other !== id)));
        void client.cancelQueries({ queryKey });
      },
    };
  };

  return groups.map(({ title }, g) => ({
    title,
    result: queries[2 * g].data?.result ?? null,
    drawn: queries[2 * g + 1].data?.drawn ?? null,
    indices: workOf(2 * g),
    intervals: workOf(2 * g + 1),
  }));
}
