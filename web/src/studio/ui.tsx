/** Small shared pieces of the studio screen. */

import type { ReactNode } from "react";
import type { Role } from "@/tables/interpret";

export const plural = (n: number, word: string) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

/** Four significant digits, for reading rather than for copying. */
export const short = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(4))) : "–");

/** "A, B and C" */
export const listText = (items: string[]): string =>
  items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;

export const FIELD =
  "h-8 min-w-0 rounded-md border border-input bg-background px-2 text-sm aria-invalid:border-destructive disabled:opacity-60";

export const ROLE_EDGE = {
  input: "border-t-primary",
  output: "border-t-output",
  ignore: "border-t-transparent",
} satisfies Record<Role, string>;

const TONES = {
  plain: "border-border bg-card",
  stop: "border-destructive/50 bg-[color-mix(in_oklab,var(--card),var(--destructive)_6%)]",
  care: "border-output/60 bg-[color-mix(in_oklab,var(--card),var(--output)_10%)]",
  ask: "border-primary/60 bg-[color-mix(in_oklab,var(--card),var(--primary)_6%)]",
};

export function Box({ tone = "plain", role, children }: { tone?: keyof typeof TONES; role?: "alert"; children: ReactNode }) {
  return (
    <div role={role} className={`space-y-3 rounded-xl border p-4 text-sm ${TONES[tone]}`}>
      {children}
    </div>
  );
}

export function Check({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <label className="flex cursor-pointer items-start gap-2.5">
      <input type="checkbox" className="mt-0.5 size-4 shrink-0 accent-primary" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{children}</span>
    </label>
  );
}
