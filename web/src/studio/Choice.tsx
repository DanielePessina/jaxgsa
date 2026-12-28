import type { ComponentProps, ReactNode } from "react";

/** One option of several, as a card with its name, an aside and a line about it. */
export function Choice({ title, aside, children, ...input }: { title: string; aside?: string } & Omit<ComponentProps<"input">, "title" | "type" | "className">): ReactNode {
  return (
    <label className="cursor-pointer rounded-lg border px-3 py-2.5 text-sm hover:bg-muted has-checked:border-primary has-checked:bg-primary/10 has-focus-visible:ring-2 has-focus-visible:ring-ring">
      <span className="flex items-center gap-2 font-medium">
        <input type="radio" className="size-4 shrink-0 accent-primary" {...input} />
        {title}
        {aside && <span className="ml-auto font-normal text-muted-foreground tabular-nums">{aside}</span>}
      </span>
      <span className="mt-0.5 block text-muted-foreground">{children}</span>
    </label>
  );
}
