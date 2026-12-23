/**
 * Inputs ranked by one index, as horizontal bars, with the other indices of
 * the method below each lead bar. What is on screen is what the PNG holds.
 */

import { useId, useMemo, useRef, useState } from "react";
import { scaleLinear } from "d3-scale";
import { Button } from "@/components/ui/button";
import { downloadBlob } from "@/site/download";
import { formatIndex } from "@/site/format";
import type { ResultSlice } from "@/site/model";

const WIDTH = 460;

const LABEL_WIDTH = 150;

const VALUE_WIDTH = 58;

const LEAD_HEIGHT = 16;

const OTHER_HEIGHT = 7;

const ROW_GAP = 14;

const TOP = 34;

/** Inputs drawn before "Show all". The value table always lists every input. */
const FIRST_ROWS = 20;

const MAX_LABEL_CHARS = 21;

const EXPORT_FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif";

const PALETTE = ["var(--chart-bar-1)", "var(--chart-bar-2)", "var(--chart-bar-3)", "var(--chart-bar-4)"];

/** Domain that always holds zero. Values that are not finite are ignored. */
export function chartDomain(values: number[]): [number, number] {
  const finite = values.filter(Number.isFinite);
  const min = finite.reduce((m, v) => Math.min(m, v), 0);
  const max = finite.reduce((m, v) => Math.max(m, v), 0);

  return min === max ? [min, min + 1] : [min, max];
}

/** Input positions from the largest lead value down. Values that are not finite come last. */
export function rankOrder(values: ArrayLike<number>): number[] {
  const key = (i: number) => (Number.isFinite(values[i]) ? values[i] : -Infinity);

  return Array.from({ length: values.length }, (_, i) => i).sort((a, b) => {
    const [ka, kb] = [key(a), key(b)];

    return ka === kb ? a - b : kb > ka ? 1 : -1;
  });
}

export function shortenLabel(label: string, max: number): string {
  return label.length <= max ? label : `${label.slice(0, Math.max(1, max - 1))}…`;
}

/**
 * Replace every `var(--name)` in serialized SVG text with its computed value,
 * so the image does not depend on the page's stylesheet.
 */
export function resolveCssVars(
  source: string,
  lookup: (name: string) => string,
  fallback = "currentColor",
): string {
  return source.replace(/var\((--[\w-]+)\)/g, (_, name: string) => lookup(name) || fallback);
}

function downloadPng(svg: SVGSVGElement, fileName: string, onError: () => void) {
  const colors = getComputedStyle(document.documentElement);
  const lookup = (name: string) => colors.getPropertyValue(name).trim();
  const { width, height } = svg.viewBox.baseVal;
  const clone = svg.cloneNode(true);

  if (!(clone instanceof Element)) return onError();

  // Firefox cannot draw an SVG image without a stated size.
  clone.setAttribute("width", String(width));
  clone.setAttribute("height", String(height));
  clone.setAttribute("font-family", EXPORT_FONT);
  const source = resolveCssVars(new XMLSerializer().serializeToString(clone), lookup);
  const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml;charset=utf-8" }));
  const image = new Image();

  image.onload = () => {
    const scale = 3;
    const canvas = document.createElement("canvas");
    canvas.width = width * scale;
    canvas.height = height * scale;
    const ctx = canvas.getContext("2d");
    URL.revokeObjectURL(url);

    if (!ctx) return onError();
    ctx.scale(scale, scale);
    ctx.drawImage(image, 0, 0, width, height);
    canvas.toBlob((blob) => (blob ? downloadBlob(`${fileName}.png`, blob) : onError()), "image/png");
  };

  image.onerror = () => {
    URL.revokeObjectURL(url);
    onError();
  };

  image.src = url;
}

export function RankChart({
  slice,
  parameters,
  main,
  title,
  fileName,
}: {
  slice: ResultSlice;
  parameters: string[];
  /** Key of the index that ranks the inputs. */
  main: string;
  title: string;
  fileName: string;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const titleId = useId();
  const [all, setAll] = useState(false);
  const [failed, setFailed] = useState(false);

  const chart = useMemo(() => {
    const lead = slice.columns.find((c) => c.key === main) ?? slice.columns[0];
    const series = [lead, ...slice.columns.filter((c) => c !== lead)];
    const order = rankOrder(lead.values);

    const x = scaleLinear()
      .domain(chartDomain(series.flatMap((c) => Array.from(c.values))))
      .range([LABEL_WIDTH + 8, WIDTH - VALUE_WIDTH]);

    const rowHeight = LEAD_HEIGHT + (series.length - 1) * (OTHER_HEIGHT + 2) + ROW_GAP;

    return { series, order, x, rowHeight, zero: x(0) };
  }, [slice, main]);

  const rows = all ? chart.order : chart.order.slice(0, FIRST_ROWS);
  const height = TOP + rows.length * chart.rowHeight;

  return (
    <div className="space-y-2">
      <svg
        ref={svg}
        viewBox={`0 0 ${WIDTH} ${height}`}
        role="img"
        aria-labelledby={titleId}
        className="block h-auto w-full"
        xmlns="http://www.w3.org/2000/svg"
      >
        <title id={titleId}>{title}. The table of all values lists every number.</title>
        <rect width={WIDTH} height={height} fill="var(--chart-surface)" />
        {chart.series.map((c, k) => (
          <g key={c.key} transform={`translate(${LABEL_WIDTH + 8 + k * 78} 10)`}>
            <rect width="10" height="10" rx="2" fill={PALETTE[k % PALETTE.length]} />
            <text x="15" y="9" fontSize="12" fill="var(--chart-label)">{c.label}</text>
          </g>
        ))}
        {rows.map((i, row) => {
          const y = TOP + row * chart.rowHeight;
          const name = shortenLabel(parameters[i], MAX_LABEL_CHARS);

          return (
            <g key={parameters[i]} transform={`translate(0 ${y})`}>
              <text x={LABEL_WIDTH} y={LEAD_HEIGHT - 3} textAnchor="end" fontSize="13" fill="var(--chart-label)">
                {name}
                {name !== parameters[i] && <title>{parameters[i]}</title>}
              </text>
              {chart.series.map((c, k) => {
                const v = c.values[i];
                const top = k === 0 ? 0 : LEAD_HEIGHT + 2 + (k - 1) * (OTHER_HEIGHT + 2);

                if (!Number.isFinite(v)) return null;
                const end = chart.x(v);

                return (
                  <rect
                    key={c.key}
                    x={Math.min(end, chart.zero)}
                    y={top}
                    width={Math.max(1.5, Math.abs(end - chart.zero))}
                    height={k === 0 ? LEAD_HEIGHT : OTHER_HEIGHT}
                    rx="2"
                    fill={PALETTE[k % PALETTE.length]}
                  >
                    <title>{`${parameters[i]}, ${c.label}: ${formatIndex(v)}`}</title>
                  </rect>
                );
              })}
              <text x={WIDTH - 4} y={LEAD_HEIGHT - 3} textAnchor="end" fontSize="13" fill="var(--chart-label)">
                {Number.isFinite(chart.series[0].values[i]) ? formatIndex(chart.series[0].values[i]) : "n/a"}
              </text>
            </g>
          );
        })}
        <line x1={chart.zero} x2={chart.zero} y1={TOP - 6} y2={height - 4} stroke="var(--chart-zero)" />
      </svg>
      <div className="flex flex-wrap items-center gap-2">
        {chart.order.length > FIRST_ROWS && (
          <Button type="button" size="sm" variant="ghost" onClick={() => setAll(!all)}>
            {all ? `Show the first ${FIRST_ROWS}` : `Show all ${chart.order.length} inputs`}
          </Button>
        )}
        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={() => {
            setFailed(false);

            if (svg.current) downloadPng(svg.current, fileName, () => setFailed(true));
          }}
        >
          Chart (.png)
        </Button>
        {failed && <span role="alert" className="text-sm text-destructive-text">The image could not be made. Download the results instead.</span>}
      </div>
    </div>
  );
}
