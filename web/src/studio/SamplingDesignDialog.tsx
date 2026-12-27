/** Describe the inputs and choose a design, to get a sampling design. Loaded when it opens. */

import { useEffect, type ClipboardEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { zodResolver } from "@hookform/resolvers/zod";
import { Controller, useFieldArray, useForm, useWatch, type Control, type UseFormReturn } from "react-hook-form";
import { Button } from "@/components/ui/button";
import { DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel, FieldLegend, FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { efastDefaultPoints, morrisLevelsWarning, plannedRuns, SIZE_KEY, type DesignForm } from "@/site/designForm";
import type { DesignMethod } from "@/site/model";
import { blankRow } from "@/site/problemRows";
import type { DesignRecipe } from "@/tables/exportTable";
import { DISTRIBUTIONS, rangeFields } from "./ColumnSettings";
import { EXAMPLES } from "./examples";
import { DESIGN_METHODS, METHOD_FACTS } from "./methodFacts";
import { rowsFromPaste } from "./pasteInputs";
import { Pick } from "./Pick";
import { BLANK_DRAFT, loadDraft, recipeOf, saveDraft, saveRecipe, studyForm, type StudyDraft } from "./recipe";
import { plural } from "./text";

type Form = UseFormReturn<StudyDraft>;

const Problem = ({ children }: { children: string | undefined }) => (children ? <FieldError className="text-destructive-text">{children}</FieldError> : null);

/** A heading above one box. The box carries the full name for a screen reader. */
const Labelled = ({ text, children }: { text: string | false; children: ReactNode }) => (
  <div className="flex min-w-0 flex-col gap-1">
    {text && <span aria-hidden className="text-xs font-medium text-muted-foreground">{text}</span>}
    {children}
  </div>
);

function InputRow({ form, index, onPaste, onRemove }: { form: Form; index: number; onPaste: (e: ClipboardEvent) => void; onRemove: (() => void) | null }) {
  const { control, register, formState } = form;
  const row = useWatch({ control, name: `inputs.${index}` });
  const above = useWatch({ control, name: `inputs.${index - 1}.dist` });
  const errors = formState.errors.inputs?.[index];
  // The headings of the row above still hold when the boxes are the same. A normal input has two lines of boxes.
  const labelled = index === 0 || row.dist !== above || row.dist === "gaussian";
  const label = row.name.trim() || `input ${index + 1}`;

  return (
    <li className="flex flex-col gap-1">
      <div className="grid grid-cols-[minmax(0,1fr)_8rem_minmax(0,1fr)_2rem] items-start gap-2">
        <Labelled text={labelled && "Name"}>
          <Input aria-label={`Name of input ${index + 1}`} placeholder="Temperature (°C)" aria-invalid={errors?.name !== undefined} {...register(`inputs.${index}.name`)} onPaste={onPaste} />
        </Labelled>
        <Labelled text={labelled && "Distribution"}><Controller
          control={control} name={`inputs.${index}.dist`}
          render={({ field }) => <Pick label={`Distribution of ${label}`} className="w-full" value={field.value} options={DISTRIBUTIONS.map(([v]) => [v, v === "uniform" ? "Uniform" : "Normal"])} onChange={field.onChange} />}
        /></Labelled>
        <div className="grid grid-cols-2 gap-2">
          {rangeFields(row.dist).map(([key, name]) => (
            <Labelled key={key} text={labelled && name}><Input aria-label={`${name} of ${label}`} placeholder={name} inputMode="decimal" aria-invalid={errors?.low !== undefined} {...register(`inputs.${index}.${key}`)} /></Labelled>
          ))}
        </div>
        <Button type="button" size="icon" variant="ghost" className={labelled ? "mt-5" : ""} aria-label={`Remove ${label}`} disabled={onRemove === null} onClick={() => onRemove?.()}><X aria-hidden /></Button>
      </div>
      <Problem>{errors?.name?.message ?? errors?.low?.message}</Problem>
    </li>
  );
}

function Inputs({ form }: { form: Form }) {
  const { fields, append, remove, replace } = useFieldArray({ control: form.control, name: "inputs" });

  const onPaste = (at: number) => (e: ClipboardEvent) => {
    const rows = rowsFromPaste(e.clipboardData.getData("text/plain"));

    if (rows.length === 0) return;
    e.preventDefault();
    replace(form.getValues("inputs").flatMap((row, i) => (i === at ? rows : [row])));
  };

  return (
    <FieldSet>
      <FieldLegend>Inputs</FieldLegend>
      <FieldDescription>Give each input the range you want to study. You can paste three columns from Excel (name, lowest, highest) into a name field.</FieldDescription>
      <ul className="flex flex-col gap-3">
        {fields.map((f, i) => <InputRow key={f.id} form={form} index={i} onPaste={onPaste(i)} onRemove={fields.length > 1 ? () => remove(i) : null} />)}
      </ul>
      <Button type="button" variant="outline" className="self-start" onClick={() => append(blankRow())}>Add an input</Button>
    </FieldSet>
  );
}

function Outputs({ form }: { form: Form }) {
  const { fields, append, remove } = useFieldArray({ control: form.control, name: "outputs" });

  return (
    <FieldSet>
      <FieldLegend>Results your model gives</FieldLegend>
      <FieldDescription>Each one becomes an empty column. For a result over time, end the name with _t and the time, for example level_t10.</FieldDescription>
      <ul className="flex flex-col gap-3">
        {fields.map((f, i) => {
          const error = form.formState.errors.outputs?.[i]?.name;

          return (
            <li key={f.id} className="flex flex-col gap-1">
              <span className="flex gap-2">
                <Input aria-label={`Name of result ${i + 1}`} placeholder="Yield (%)" aria-invalid={error !== undefined} {...form.register(`outputs.${i}.name`)} />
                <Button type="button" size="icon" variant="ghost" aria-label={`Remove result ${i + 1}`} disabled={fields.length === 1} onClick={() => remove(i)}><X aria-hidden /></Button>
              </span>
              <Problem>{error?.message}</Problem>
            </li>
          );
        })}
      </ul>
      <Button type="button" variant="outline" className="self-start" onClick={() => append({ name: "" })}>Add a result</Button>
    </FieldSet>
  );
}

const SIZE_LABEL = {
  sobol: "Base samples",
  morris: "Paths through the input space",
  kucherenko: "Runs to aim for",
  efast: "Points per input",
} satisfies Record<DesignMethod, string>;

function useRuns(control: Control<StudyDraft>) {
  const [size, inputs] = useWatch({ control, name: ["size", "inputs"] });

  return (m: DesignMethod) => plannedRuns(m, size, inputs.length);
}

function Method({ form, methods }: { form: Form; methods: readonly DesignMethod[] }) {
  const { control, register, formState } = form;
  const method = useWatch({ control, name: "method" });
  const inputs = useWatch({ control, name: "inputs" });
  const levels = useWatch({ control, name: "size.nLevels" });
  const runsOf = useRuns(control);
  const oddLevels = method === "morris" ? morrisLevelsWarning(levels) : null;

  const size = (key: keyof DesignForm, label: string, placeholder?: string) => (
    <Field>
      <FieldLabel htmlFor={`size-${key}`}>{label}</FieldLabel>
      <Input id={`size-${key}`} inputMode="numeric" placeholder={placeholder} aria-invalid={formState.errors.size?.[key] !== undefined} {...register(`size.${key}`)} />
      <Problem>{formState.errors.size?.[key]?.message}</Problem>
      {key === "nLevels" && oddLevels && <FieldDescription className="text-output-text">{oddLevels}</FieldDescription>}
    </Field>
  );

  return (
    <FieldSet>
      <FieldLegend>Method</FieldLegend>
      <FieldDescription>Each method needs its own set of runs. More runs give steadier results.</FieldDescription>
      <div className="grid gap-3">
        {methods.map((m) => {
          const runs = runsOf(m);

          return (
            <label key={m} className="cursor-pointer rounded-lg border p-3 text-sm hover:bg-muted has-checked:border-primary has-checked:bg-primary/10 has-focus-visible:ring-2 has-focus-visible:ring-ring">
              <span className="flex items-center gap-2 font-medium">
                <input type="radio" value={m} className="size-4 accent-primary" {...register("method")} />
                {METHOD_FACTS[m].title}
                {/* Duplicate points are dropped, so this is an upper bound. */}
                <span className="ml-auto font-normal text-muted-foreground tabular-nums">{runs === null ? "" : `up to ${plural(runs, "run")}`}</span>
              </span>
              <span className="mt-1 block text-muted-foreground">{METHOD_FACTS[m].measures}</span>
            </label>
          );
        })}
      </div>
      <FieldGroup className="grid grid-cols-2 items-start gap-4">
        {size(SIZE_KEY[method], SIZE_LABEL[method], method === "efast" ? String(efastDefaultPoints(inputs.length)) : undefined)}
        {method === "morris" && size("nLevels", "Levels per input")}
        {size("seed", "Random seed")}
      </FieldGroup>
    </FieldSet>
  );
}

export default function SamplingDesignDialog({ available, onMake }: { available: readonly string[]; onMake: (recipe: DesignRecipe) => void }) {
  // Errors show on submit only. One that appears on leaving a box moves the button under the pointer, and the click is lost.
  const form = useForm<StudyDraft>({ resolver: zodResolver(studyForm), defaultValues: loadDraft() });

  // Kept while the user types, so a closed page loses nothing.
  useEffect(() => form.subscribe({ formState: { values: true }, callback: ({ values }) => saveDraft(values) }), [form]);

  const loadExample = (id: string) => {
    const example = EXAMPLES.find((e) => e.id === id);

    if (example) form.reset({ ...form.getValues(), inputs: example.inputs, outputs: example.outputs.map((name) => ({ name })) });
    saveDraft(form.getValues());
  };

  return (
    <DialogContent className="flex max-h-[calc(100dvh-4rem)] flex-col gap-0 p-0 sm:max-w-5xl">
      <DialogHeader className="border-b p-6 pr-14">
        <DialogTitle className="text-lg">Generate a sampling design</DialogTitle>
        <DialogDescription>The studio plans the runs. You run your model once per row, and bring the table back.</DialogDescription>
      </DialogHeader>
      <form
        className="flex min-h-0 flex-1 flex-col"
        onSubmit={(e) =>
          void form.handleSubmit((draft) => {
            const recipe = recipeOf(draft);
            saveRecipe(recipe);
            onMake(recipe);
          })(e)
        }
      >
        <div className="grid min-h-0 flex-1 gap-8 overflow-y-auto p-6 md:grid-cols-[3fr_2fr]">
          <div className="flex flex-col gap-8">
            <Inputs form={form} />
            <Outputs form={form} />
          </div>
          <Method form={form} methods={DESIGN_METHODS.filter((m) => available.includes(m))} />
        </div>
        <DialogFooter className="m-0 items-center px-6">
          <Pick label="Fill in an example" className="mr-auto" value="" options={[["", "Fill in an example"], ...EXAMPLES.map((x): [string, string] => [x.id, x.label])]} onChange={loadExample} />
          <Button type="button" variant="ghost" onClick={() => form.reset(BLANK_DRAFT)}>Clear the form</Button>
          <Button type="submit">Generate the design</Button>
        </DialogFooter>
      </form>
    </DialogContent>
  );
}
