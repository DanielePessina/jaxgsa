/** The walkthrough: a few steps that point at the real parts of the page. driver.js shows them, and handles focus, Esc and the arrow keys. */

import { driver, type DriveStep } from "driver.js";
import "driver.js/dist/driver.css";

interface Stop {
  /** The `data-tour` of the part of the page. */
  part: string;
  title: string;
  description: string;
  side: "bottom" | "top" | "left" | "right";
}

const step = (part: string, title: string, description: string, side: Stop["side"]): Stop => ({ part, title, description, side });

const selector = (part: string) => `[data-tour="${part}"]`;

const STOPS: Stop[] = [
  step("table", "Your table", "One row per run. The line under the title says how the rows were sampled. The columns are grouped into inputs, outputs and ignored ones. A click on the name of a group folds it.", "right"),
  step("column", "Settings of a column", "The arrow opens the settings: input, output or ignored, and the range of an input.", "bottom"),
  step("next", "What comes next", "Download the design, run your model once per row, and bring the table back. The results then appear here.", "left"),
  step("waiting", "The results appear here", "The line above the table says what is needed first.", "left"),
  step("output", "One output at a time", "All numbers on this side belong to this output. A click on an output in the table changes it too.", "bottom"),
  step("methods", "Choose the methods", "This line opens the list of methods. A click turns one on or off, and some start off. The grey ones cannot use this table, and the reason stands below them.", "bottom"),
  step("grid", "Every input in every method", "Each column has its own scale, so compare bars within a column. ± is the 95% interval, and the small number at the right is the rank. The arrow beside a method sorts by it.", "left"),
  step("method", "One method in detail", "The name opens all its numbers and how well it worked. The question mark explains what it measures. Under it stands the index that the column shows.", "bottom"),
  step("plot", "The rows behind the numbers", "Your rows for one input and the output. A click on another input changes it. With optimal transport, a switch shows the mean and the spread in place of the median.", "top"),
  step("about", "Notes on the results", "This line opens what is good to know: how to read the columns, which runs are used, and how many are left out.", "top"),
  step("export", "Take the results with you", "Excel, CSV or an image. Help and this tour stay in the header.", "bottom"),
];

/** The parts that are not on screen are left out. A table without results has no grid, for example. */
export function startTour(onEnd: () => void): void {
  const steps = STOPS.flatMap(({ part, title, description, side }): DriveStep[] =>
    document.querySelector(selector(part)) ? [{ element: selector(part), popover: { title, description, side, align: "start" } }] : []);

  driver({
    steps,
    // During its animation driver.js ignores the arrow keys, so a fast key press would be lost.
    animate: false,
    showProgress: true,
    progressText: "{{current}} of {{total}}",
    disableActiveInteraction: true,
    overlayOpacity: 0.45,
    stagePadding: 4,
    popoverClass: "studio-tour",
    nextBtnText: "Next",
    prevBtnText: "Back",
    doneBtnText: "Done",
    onDestroyed: onEnd,
  }).drive();
}
