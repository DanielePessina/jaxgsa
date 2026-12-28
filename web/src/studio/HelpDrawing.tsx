/** One small drawing for the methods where a picture says it faster than the words. */

import type { MethodKey } from "./methodFacts";

const WIDTH = 360;

const HEIGHT = 96;

const FLOOR = 84;

type Curve = (t: number) => number;

const bell = (centre: number, width: number): Curve => (t) => Math.exp(-(((t - centre) / width) ** 2) / 2) / width;

/** Every row, and the rows of one slice of the input. */
const ALL = bell(0.45, 0.16);

const SLICE = bell(0.62, 0.1);

const STEPS = Array.from({ length: 121 }, (_, i) => i / 120);

const path = (points: [number, number][]) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

const density = (f: Curve): [number, number][] => STEPS.map((t) => [t * WIDTH, FLOOR - 18 * f(t)]);

/** The rising curve: the share of the rows up to each output value. */
function rising(f: Curve): [number, number][] {
  const sums: number[] = [];

  for (const t of STEPS) sums.push((sums.at(-1) ?? 0) + f(t));

  return sums.map((s, i) => [STEPS[i] * WIDTH, FLOOR - (72 * s) / (sums.at(-1) ?? 1)]);
}

const INPUT = "fill-none stroke-primary stroke-2";

const REST = "fill-none stroke-muted-foreground stroke-[1.5]";

function Borgonovo() {
  const [all, slice] = [density(ALL), density(SLICE)];

  return (
    <>
      <path d={`${path(all)}${path([...slice].reverse()).replace("M", "L")}Z`} fillRule="evenodd" className="fill-primary/20" />
      <path d={path(all)} className={REST} />
      <path d={path(slice)} className={INPUT} />
    </>
  );
}

function Pawn() {
  const [all, slice] = [rising(ALL), rising(SLICE)];
  const at = all.reduce((best, [, y], i) => (slice[i][1] - y > slice[best][1] - all[best][1] ? i : best), 0);

  return (
    <>
      <path d={path(all)} className={REST} />
      <path d={path(slice)} className={INPUT} />
      <path d={`M${all[at][0]} ${all[at][1]}V${slice[at][1]}`} className="stroke-foreground stroke-2" />
    </>
  );
}

/** The variance as one bar: input A alone, both together, input B alone. */
function Shares({ split }: { split: boolean }) {
  const y = 34;

  return (
    <>
      <rect x="0" y={y} width="150" height="28" className="fill-primary/70" />
      <rect x="150" y={y} width="100" height="28" className="fill-primary/25" />
      <rect x="250" y={y} width="110" height="28" className="fill-muted-foreground/40" />
      <g className="fill-foreground text-[11px]">
        <text x="75" y="24" textAnchor="middle">A alone</text>
        <text x="200" y="24" textAnchor="middle">A with B</text>
        <text x="305" y="24" textAnchor="middle">B alone</text>
        {split ? (
          <>
            <text x="100" y="84" textAnchor="middle">Sh of A</text>
            <text x="280" y="84" textAnchor="middle">Sh of B</text>
          </>
        ) : (
          <>
            <text x="4" y="78">S1 of A</text>
            <text x="4" y="94">ST of A</text>
          </>
        )}
      </g>
      <path className="fill-none stroke-foreground" d={split ? "M1 66v4h198v-4M201 66v4h158v-4M200 34v28" : "M50 74h100M50 90h200M150 71v6M250 87v6"} />
    </>
  );
}

/** One input at a time moves from a starting point. */
function Morris() {
  const start: [number, number][] = [[60, 70], [170, 50], [270, 76]];

  return (
    <>
      <path className="fill-none stroke-border" d={`M0 ${FLOOR + 8}H${WIDTH}M0 4V${FLOOR + 8}`} />
      {start.map(([x, y]) => (
        <g key={x}>
          <path className={INPUT} d={`M${x} ${y}h54`} />
          <path className={REST} d={`M${x + 54} ${y}v-34`} />
          <circle cx={x} cy={y} r="4" className="fill-foreground" />
          <circle cx={x + 54} cy={y} r="3" className="fill-primary" />
          <circle cx={x + 54} cy={y - 34} r="3" className="fill-muted-foreground" />
        </g>
      ))}
    </>
  );
}

/** The rows of a slice move away from all rows, and lie closer together. */
function Transport() {
  const [all, slice] = [density(ALL), density(SLICE)];
  const [from, to] = [0.45 * WIDTH, 0.62 * WIDTH];

  return (
    <>
      <path d={path(all)} className={REST} />
      <path d={path(slice)} className={INPUT} />
      <path d={`M${from} ${FLOOR}V8M${to} ${FLOOR}V8`} className="stroke-foreground/50" strokeDasharray="2 3" />
      <path d={`M${from} 14H${to - 1}m-6 -4l6 4l-6 4`} className="fill-none stroke-foreground stroke-2" />
    </>
  );
}

/** The outputs in the order of an input that matters, and of one that does not. */
function Neighbours() {
  const wave = Array.from({ length: 14 }, (_, i) => 48 - 30 * Math.sin((i / 13) * 5));
  // The same heights in another order.
  const mixed = wave.map((_, i) => wave[(i * 5 + 3) % 14]);

  return [wave, mixed].map((heights, half) => {
    const points = heights.map((y, i): [number, number] => [12 + half * 190 + i * 11.5, y]);

    return (
      <g key={half}>
        <path d={path(points)} className={half === 0 ? INPUT : REST} />
        {points.map(([x, y]) => <circle key={x} cx={x} cy={y} r="3" className={half === 0 ? "fill-primary" : "fill-muted-foreground"} />)}
      </g>
    );
  });
}

/** Every pair of rows, stronger when the two are alike: in an input, in an output that follows it, and in one that does not. */
function Pairs() {
  const n = 9;
  const input = Array.from({ length: n }, (_, i) => i / (n - 1));
  const orders = [input, input.map((v) => v ** 1.6), input.map((_, i) => input[(i * 4 + 2) % n])];

  return orders.map((values, k) => values.map((a, i) => values.map((b, j) => (
    <rect key={`${k} ${i} ${j}`} x={k * 126 + j * 9} y={7 + i * 9} width="8.2" height="8.2" opacity={0.08 + 0.92 * Math.exp(-(((a - b) / 0.2) ** 2))} className={k === 2 ? "fill-muted-foreground" : "fill-primary"} />
  ))));
}

/** The curve of one input through the rows, and the surface of two inputs. */
function CurveAndSurface() {
  const curve = (t: number) => 50 - 30 * Math.sin(4.6 * t + 0.4);
  const line = STEPS.map((t): [number, number] => [6 + 168 * t, curve(t)]);

  return (
    <>
      {Array.from({ length: 26 }, (_, i) => (
        <circle key={i} cx={6 + 168 * (i / 25)} cy={curve(i / 25) + 13 * Math.sin(i * 7.3)} r="2.5" className="fill-muted-foreground" />
      ))}
      <path d={path(line)} className={INPUT} />
      {Array.from({ length: 81 }, (_, k) => {
        const [i, j] = [k % 9, Math.floor(k / 9)];

        return <rect key={k} x={230 + i * 9} y={7 + j * 9} width="8.2" height="8.2" opacity={0.1 + 0.9 * (i / 8) * (1 - j / 8)} className="fill-primary" />;
      })}
    </>
  );
}

/** Bumps of one width with other heights, and their sum through the rows. */
function Bumps() {
  const bumps = [[0.08, 22], [0.27, 40], [0.5, -16], [0.72, 34], [0.93, 14]].map(([at, height]) => (t: number) => height * Math.exp(-(((t - at) / 0.13) ** 2)));
  const sum = (t: number) => bumps.reduce((all, bump) => all + bump(t), 0);
  const point = (height: (t: number) => number) => (t: number): [number, number] => [6 + 348 * t, 66 - 1.15 * height(t)];

  return (
    <>
      {bumps.map((bump, i) => <path key={i} d={path(STEPS.map(point(bump)))} className={REST} />)}
      <path d={path(STEPS.map(point(sum)))} className={INPUT} />
      {Array.from({ length: 24 }, (_, i) => point(sum)(i / 23)).map(([x, y], i) => <circle key={x} cx={x} cy={y + 4 * Math.sin(i * 7.3)} r="2.5" className="fill-muted-foreground" />)}
    </>
  );
}

const DRAWINGS: Partial<Record<MethodKey, { picture: () => React.ReactNode; text: string }>> = {
  sobol: { picture: () => <Shares split={false} />, text: "The variance of an output with two inputs, A and B. ST counts the part that both make together, S1 does not." },
  shapley: { picture: () => <Shares split />, text: "The variance of an output with two inputs, A and B. Each gets half of the part that both make together." },
  morris: { picture: Morris, text: "Three starting points in the space of two inputs. From each, one input moves, then the other." },
  hdmr: { picture: CurveAndSurface, text: "Left: the rows, sorted by one input, and the curve fitted to them. Right: the surface of two inputs seen from above, in a stronger colour where both together raise the output more." },
  vkoga: { picture: Bumps, text: "The rows (dots), the bumps (grey) and their sum (coloured), along one input. All bumps have the same width. A bump can point down." },
  rank: { picture: Neighbours, text: "The same outputs, sorted by an input that matters (left) and by one that does not (right). On the left, neighbours have similar outputs." },
  borgonovo: { picture: Borgonovo, text: "The spread of the output for all rows (grey) and for one slice of the input (coloured). delta is half of the shaded area, averaged over the slices." },
  optimal_transport: { picture: Transport, text: "The spread of the output for all rows (grey) and for one slice of the input (coloured). The arrow is the shift of the mean, which gives the advective part. The slice is also narrower, which gives the diffusive part." },
  hsic: { picture: Pairs, text: "Each square is a pair of rows, in a stronger colour when the two are alike. Left: alike in the input. Middle: alike in an output that follows the input, so the patterns match. Right: alike in an output that does not." },
  pawn: { picture: Pawn, text: "The share of rows below each output value, for all rows (grey) and for one slice of the input (coloured). The upright line is the largest gap." },
};

export function HelpDrawing({ method }: { method: MethodKey }) {
  const drawing = DRAWINGS[method];

  return drawing ? (
    <figure>
      <svg aria-hidden viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="w-full max-w-sm">{drawing.picture()}</svg>
      <figcaption className="mt-2 text-xs text-muted-foreground">{drawing.text}</figcaption>
    </figure>
  ) : null;
}
