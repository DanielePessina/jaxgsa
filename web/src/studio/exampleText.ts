/** The words of the panel about an example. Facts only, from the papers and the formulas. */

import campbell2d from "./equations/campbell2d.tex";
import ishigami from "./equations/ishigami.tex";
import linear from "./equations/linear.tex";
import reactor from "./equations/reactor.tex";
import sobolG from "./equations/sobolG.tex";
import spill from "./equations/spill.tex";
import { CAMPBELL_POINTS, SPILL_POINTS, type ExampleId } from "./examples";

export interface ExampleInput {
  /** As in the equation. A number at the end is an index: x1. */
  symbol: string;
  meaning: string;
  unit?: string;
}

export interface ExampleText {
  what: string;
  /** MathML. */
  equation: string;
  /** What the equation needs beside the two tables. */
  where: string[];
  /** In the order of the example. */
  inputs: ExampleInput[];
  /** Why the inputs have no unit. Null when they have one. */
  noUnits: string | null;
  /** What each output is, in the order of the example. */
  outputs: string[];
  source: string | null;
  references: { text: string; url: string }[];
}

const NUMBERS = "The inputs are plain numbers without a unit.";

const benchmark = (file: string) => ({ text: `${file}.py in the jaxgsa package`, url: `https://github.com/DanielePessina/jaxgsa/blob/master/src/jaxgsa/benchmarks/${file}.py` });

const LINEAR = {
  equation: linear,
  inputs: [1, 2, 3].map((i) => ({ symbol: `x${i}`, meaning: `Has the factor ${i}` })),
  noUnits: NUMBERS,
  outputs: ["The value of the function"],
  source: "This function has no paper. The exact indices follow from the factors and the variances of the inputs.",
};

const G_COEFFICIENTS = [0, 1, 4.5, 9, 99, 99, 99, 99];

export const EXAMPLE_TEXT = {
  reactor: {
    what: "A model of a chemical reactor, made up for the studio. The yield grows with temperature, catalyst and time, and is highest at pH 7. The purity falls when the temperature or the yield rises.",
    equation: reactor,
    where: ["r is the reaction rate. The table looks like a lab export: it also has columns that the model does not use, and its numbers are rounded to 3 decimals."],
    inputs: [
      { symbol: "T", meaning: "Temperature", unit: "°C" },
      { symbol: "c", meaning: "Amount of catalyst", unit: "g/L" },
      { symbol: "t", meaning: "Residence time", unit: "min" },
      { symbol: "pH", meaning: "Acidity", unit: "none" },
    ],
    noUnits: null,
    outputs: ["Y, the yield in %", "P, the purity in %"],
    source: "This model has no paper.",
    references: [],
  },
  spill: {
    what: "An accident spills a pollutant into a channel. A second spill of the same mass follows at another place, about 30 time units later. The model gives the concentration at each place and time.",
    equation: spill,
    where: [
      "s is the place and t is the time. The first spill is at s = 0 and t = 0.",
      "The bold 1 is 1 after the second spill and 0 before it. So L and tau have no effect on the outputs at time 15.",
      "At time 40, tau has almost no effect. It matters only just after the second spill.",
      "f is a scaled concentration: √(4π) times the concentration.",
    ],
    inputs: [
      { symbol: "M", meaning: "Mass spilled at each of the two places" },
      { symbol: "D", meaning: "Diffusion rate in the channel" },
      { symbol: "L", meaning: "Place of the second spill" },
      { symbol: "τ", meaning: "Time of the second spill" },
    ],
    noUnits: "The reference page gives no units.",
    outputs: SPILL_POINTS.map(({ s, t }) => `f at place ${s} and time ${t}, ${t < 30 ? "before" : "after"} the second spill`),
    source: null,
    references: [
      { text: "Bliznyuk et al. (2008), Journal of Computational and Graphical Statistics 17(2), 270-294", url: "https://doi.org/10.1198/106186008X320681" },
      { text: "Environmental model in the Virtual Library of Simulation Experiments", url: "https://www.sfu.ca/~ssurjano/environ.html" },
    ],
  },
  campbell2d: {
    what: "A test function that gives a whole map for each run. It was made so that the inputs matter in different parts of the map.",
    equation: campbell2d,
    where: ["z1 and z2 are the coordinates on the map. Both go from -90 to 90. The example uses five points of the map."],
    inputs: [
      { symbol: "x1", meaning: "Height and width of the first bell curve, and growth of the second term" },
      { symbol: "x2", meaning: "Place of the first bell curve, and size of the second term" },
      { symbol: "x3", meaning: "Height of the second bell curve" },
      { symbol: "x4", meaning: "Size of the second term" },
      { symbol: "x5", meaning: "Height and width of the second bell curve" },
      { symbol: "x6", meaning: "Place of the second bell curve, and size of the last term" },
      { symbol: "x7", meaning: "Growth of the last term" },
      { symbol: "x8", meaning: "Size of the last term" },
    ],
    noUnits: NUMBERS,
    outputs: CAMPBELL_POINTS.map(({ z1, z2 }) => (z1 === 0 ? "The centre of the map" : `The map at z1 = ${z1} and z2 = ${z2}`)),
    source: null,
    references: [
      { text: "Marrel et al. (2011), Environmetrics 22, 383-397, equation 6", url: "https://doi.org/10.1002/env.1071" },
      { text: "The same paper on arXiv", url: "https://arxiv.org/abs/0911.1189" },
    ],
  },
  ishigami: {
    what: "A test function with waves. x3 has no effect alone. It acts only together with x1.",
    equation: ishigami,
    where: [],
    inputs: [
      { symbol: "x1", meaning: "Acts alone and together with x3" },
      { symbol: "x2", meaning: "Acts alone" },
      { symbol: "x3", meaning: "Acts only together with x1" },
    ],
    noUnits: NUMBERS,
    outputs: ["The value of the function"],
    source: null,
    references: [{ text: "Ishigami & Homma (1990), First International Symposium on Uncertainty Modeling and Analysis, 398-403", url: "https://doi.org/10.1109/ISUMA.1990.151285" }],
  },
  linear: {
    ...LINEAR,
    what: "A sum of three inputs with different factors. Nothing interacts, so S1 and ST are equal.",
    where: [],
    references: [benchmark("linear")],
  },
  gaussian_linear: {
    ...LINEAR,
    what: "The same sum as the linear example, with normal inputs. Nothing interacts, so S1 and ST are equal.",
    where: [],
    references: [benchmark("gaussian_linear")],
  },
  sobol_g: {
    what: "A product with one part for each input. The number a of an input sets how much it matters: a small a means a large effect.",
    equation: sobolG,
    where: [],
    inputs: G_COEFFICIENTS.map((a, i) => ({ symbol: `x${i + 1}`, meaning: `Its a is ${a}` })),
    noUnits: NUMBERS,
    outputs: ["The value of the function"],
    source: null,
    references: [{ text: "Saltelli & Sobol' (1995), Reliability Engineering & System Safety 50, 225-239", url: "https://doi.org/10.1016/0951-8320(95)00099-2" }],
  },
} satisfies Record<ExampleId, ExampleText>;
