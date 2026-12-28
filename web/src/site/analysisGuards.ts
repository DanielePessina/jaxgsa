/**
 * Pure checks around a fit: the PCE order field, and the messages about fit
 * quality and short eFAST curves.
 */

import { NEAR_SINGULAR, RIDGE_SENSITIVITY } from "@/jaxgsa/pce/leastSquares";
import type { HdmrDiagnostics } from "@/jaxgsa/hdmr/fit";
import type { FitQuality, HeldOutFit } from "./model";

/** `POORFIT_THRESHOLD` in `src/jaxgsa/_core/fit_quality.py`. */
const POORFIT_THRESHOLD = 0.5;

/**
 * `LOO_RATIO_THRESHOLD` in `fit_quality.py`: the leave-one-out R-squared
 * falls to `POORFIT_THRESHOLD` when `cv_rmse / std(Y)` reaches this value.
 */
const LOO_RATIO_THRESHOLD = Math.sqrt(1 - POORFIT_THRESHOLD);

export type NumberParse =
  | { ok: true; value: number }
  | { ok: false; message: string };

/** Fewer resamples make the ends of an interval jump. More make it slow and change little. */
const RESAMPLES = { least: 100, most: 10_000 };

export function parseResamples(text: string): NumberParse {
  const value = /^\d+$/.test(text.trim()) ? Number(text.trim()) : NaN;

  return value >= RESAMPLES.least && value <= RESAMPLES.most
    ? { ok: true, value }
    : { ok: false, message: `Enter a whole number from ${RESAMPLES.least} to ${RESAMPLES.most.toLocaleString("en")}.` };
}

/**
 * Read the PCE order field. The order must be a whole number of at least 1
 * (Python raises `order must be >= 1`). An empty field is an error, not 0.
 */
export function parseOrder(text: string): NumberParse {
  const trimmed = text.trim();

  if (trimmed === "") {
    return { ok: false, message: "Enter a PCE order. It must be a whole number of 1 or more." };
  }

  if (!/^[+-]?\d+$/.test(trimmed)) {
    return { ok: false, message: "The PCE order must be a whole number of 1 or more." };
  }

  const value = Number(trimmed);

  if (!Number.isSafeInteger(value) || value < 1) {
    return { ok: false, message: "The PCE order must be a whole number of 1 or more." };
  }

  return { ok: true, value };
}

/** Fit quality of one output slice, labelled for messages. */
export interface SliceFit extends FitQuality {
  label: string;
}

export interface OrderInfo {
  requested: number;
  effective: number;
  nRows: number;
}

function fixed(v: number): string {
  return v.toFixed(2);
}

/**
 * The warnings Python's `jaxgsa.pce.analyze` raises about the fit, in plain
 * words and with the same thresholds:
 *
 * - order reduced to fit the sample budget,
 * - a design that is near singular,
 * - indices that depend on the ridge,
 * - `explained_variance` below 0.5 on the worst slice,
 * - `cv_rmse / std(Y)` above sqrt(0.5) on the worst slice, unless the
 *   in-sample fit already failed (that is underfitting, not overfitting).
 *
 * Slices whose numbers are not finite are skipped, as in Python.
 */
export function pceFitWarnings(
  fits: SliceFit[],
  order: OrderInfo,
  fitRatio = 0.5,
): string[] {
  const out: string[] = [];

  if (order.effective < order.requested) {
    out.push(
      `The PCE order was lowered from ${order.requested} to ${order.effective} so the number of terms fits ` +
        `the sample budget (fit_ratio ${fitRatio}, ${order.nRows} rows). Add runs to use a higher order.`,
    );
  }

  // All outputs share the design, so the first fit speaks for it.
  if (fits.some((f) => f.pivotShare < NEAR_SINGULAR)) {
    out.push("Your rows hardly separate some terms of the polynomial. The indices can be wrong. Use a lower order, add rows, or ignore inputs that move together.");
  } else {
    const moved = Math.max(0, ...fits.map((f) => f.ridgeSensitivity));

    if (moved > RIDGE_SENSITIVITY) {
      out.push(`The indices depend on a small stabilising term in the fit: ST moves by ${Number(moved.toPrecision(2))} when that term doubles. This happens when the values fill a small part of the input ranges. Check the ranges, or use a lower order.`);
    }
  }

  const explained = fits.filter((f) => Number.isFinite(f.explainedVariance));
  let poorFit = false;

  if (explained.length > 0) {
    const worst = explained.reduce((a, b) => (b.explainedVariance < a.explainedVariance ? b : a));

    if (worst.explainedVariance < POORFIT_THRESHOLD) {
      poorFit = true;
      out.push(
        `Explained variance is ${fixed(worst.explainedVariance)} on ${worst.label}, below ${POORFIT_THRESHOLD}. ` +
          "The surrogate leaves more than half of the output variance unexplained. " +
          "Every index is computed from the fit, so the indices describe the surrogate and not your model. " +
          "Raise the order until the leave-one-out error stops falling.",
      );
    }
  }

  const ratios = fits.flatMap((f) => {
    const ratio = f.cvRmse / f.stdY;

    return Number.isFinite(ratio) ? [{ f, ratio }] : [];
  });

  if (ratios.length > 0 && !poorFit) {
    const worst = ratios.reduce((a, b) => (b.ratio > a.ratio ? b : a));

    if (worst.ratio > LOO_RATIO_THRESHOLD) {
      out.push(
        `The leave-one-out error is ${fixed(worst.ratio)} times the spread of the output (std Y) on ${worst.f.label}. ` +
          "The surrogate predicts less than half of the output variance for runs it has not seen. " +
          "A high in-sample fit does not show this overfit. Use a lower order or add runs.",
      );
    }
  }

  return out;
}

/** `_RELIABLE_ROWS` in `src/jaxgsa/hdmr/_analyze.py`. */
const HDMR_ROWS = 300;

/** `OVERFIT_THRESHOLD` in `fit_quality.py`. */
const OVERFIT_THRESHOLD = 1.3;

/** The warnings of `jaxgsa.hdmr.analyze` about the fit, with the same thresholds. */
export function hdmrFitWarnings(fits: (HdmrDiagnostics & { label: string })[], rows: number, inputs: number): string[] {
  const coefficients = 4 * inputs + 8 * inputs * (inputs - 1);
  const known = fits.filter((f) => Number.isFinite(f.total)).sort((a, b) => a.total - b.total);
  const [lowest, highest] = [known.at(0), known.at(-1)];

  return [
    ...(rows < HDMR_ROWS ? [`Below ${HDMR_ROWS} rows, the numbers of HDMR may be unstable. There are ${rows}.`] : []),
    ...(coefficients > 0.8 * rows ? [`The curves and surfaces have ${coefficients.toLocaleString("en")} coefficients for ${rows.toLocaleString("en")} rows, so they can follow the noise. ST may be too small or too large, and the fit looks better than it is.`] : []),
    ...(lowest && lowest.total < POORFIT_THRESHOLD ? [`The shares of all curves and surfaces add up to ${fixed(lowest.total)} on ${lowest.label}. They leave more than half of the output variance unexplained, so the indices describe the fit and not your model.`] : []),
    ...(highest && highest.total > OVERFIT_THRESHOLD ? [`The shares of all curves and surfaces add up to ${fixed(highest.total)} on ${highest.label}, more than the variance of the output. They overlap, so the indices are not reliable.`] : []),
  ];
}

/** The warning of `jaxgsa.vkoga.analyze` about a poor fit, with the same threshold. */
export function vkogaFitWarnings({ cvRmse, stdY }: HeldOutFit, label: string): string[] {
  const ratio = cvRmse / stdY;

  return ratio > 0.5 ? [`For rows that it has not seen, the error of the VKOGA fit is ${fixed(ratio)} times the spread of ${label}. The fit misses a large part of the variation. The indices describe the fit and not your model, and their order can be wrong too.`] : [];
}

/**
 * eFAST accuracy hint. Python only rejects a curve shorter than the minimum;
 * it does not warn about a short one. The studio adds this hint on its own.
 * On Ishigami (D = 3), S1 of x2 over 6 seeds (analytic 0.442) ranged from
 * 0.31 to 0.81 at 129 points per curve. At 257 and 513 points every seed was
 * within 0.002. The error at short curves depends on the seed.
 */
export const EFAST_LOW_N = 257;

/** Goes with every eFAST design. */
export const EFAST_NO_INTERVAL = "eFAST has no interval, because each input has one search curve and there is nothing to resample.";

export function efastLowNWarning(nPerCurve: number): string | null {
  if (!Number.isFinite(nPerCurve) || nPerCurve >= EFAST_LOW_N) return null;

  return (
    `This eFAST design has ${nPerCurve} points per curve. Short curves can give large errors that change with the seed. ` +
    "On the Ishigami test function, S1 of x2 ranged from 0.31 to 0.81 over 6 seeds at 129 points (analytic value 0.44). " +
    `At ${EFAST_LOW_N} points and above, every seed was within 0.002. ` +
    `Use at least ${EFAST_LOW_N} points per curve, or re-run with another seed to check the result. ` +
    "This is a studio hint, not a Python rule."
  );
}
