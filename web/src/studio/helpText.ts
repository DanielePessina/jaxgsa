/** The words of the help pane. Facts only: the studio gives no advice. The facts come from the package docs. */

import type { MethodKey } from "./methodFacts";

export interface MethodHelp {
  question: string;
  how: string;
  read: string;
  data: string;
  sobol: string;
  references: ({ text: string } & ({ doi: string } | { url: string }))[];
}

export const METHOD_HELP = {
  sobol: {
    question: "How much of the output variance comes from each input?",
    how: "The variance of the output is split into shares. S1 is the share of one input alone. ST also counts every interaction with other inputs. The design makes two random tables of runs. For each input it then takes one column from the second table into the first one (the Saltelli column-swap scheme). Comparing the outputs gives the shares.",
    read: "From 0 to 1. S1 = 0 means that the input explains nothing alone. ST = 0 means that it has no part in the variance at all. ST minus S1 is the part from interactions. With few runs, noise can push a value a little below 0, or S1 above ST.",
    data: "Runs from a Sobol sampling design, with independent inputs.",
    sobol: "These are the Sobol indices.",
    references: [
      { text: "Sobol' (2001)", doi: "10.1016/S0378-4754(00)00270-6" },
      { text: "Saltelli et al. (2010)", doi: "10.1016/j.cpc.2009.09.018" },
    ],
  },
  morris: {
    question: "How much does the output change when one input moves and the others stay?",
    how: "From many starting points, one input at a time moves by a step. Each output change, divided by the step, is one effect. The step counts as a part of the input's range, so inputs with different units can be compared. mu* is the mean size of the effects, mu is their mean with sign, and sigma is their spread.",
    read: "mu* starts at 0, has no upper limit and has the unit of the output. 0 means that no step changed the output. A sigma that is large next to mu* means that the effect depends on the place: the input is curved, interacts, or both. mu near 0 with a large mu* means that ups and downs cancel.",
    data: "Runs from a Morris sampling design.",
    sobol: "Morris does not split the variance, so its numbers are not shares and do not add up to 1.",
    references: [
      { text: "Morris (1991)", doi: "10.1080/00401706.1991.10484804" },
      { text: "Campolongo, Cariboni & Saltelli (2007)", doi: "10.1016/j.envsoft.2006.10.004" },
    ],
  },
  kucherenko: {
    question: "How much of the output variance comes from each input, also when inputs depend on each other?",
    how: "The design keeps some inputs and draws the others again, given the kept ones. So every run respects the way in which the inputs go together. S1 and ST come from comparing these runs.",
    read: "From 0 to 1, like Sobol indices. When inputs depend on each other, S1 can be larger than ST, because S1 then also counts what the input shares with the others. In the studio, only noise can cause this.",
    data: "Runs from a Kucherenko sampling design. The studio samples independent inputs only. The Python package also handles dependent ones.",
    sobol: "With independent inputs, S1 and ST are the Sobol indices, found from another design.",
    references: [{ text: "Kucherenko, Tarantola & Annoni (2012)", doi: "10.1016/j.cpc.2011.12.020" }],
  },
  efast: {
    question: "How much of the output variance comes from each input?",
    how: "All inputs swing up and down at the same time, each at its own speed. The input under study swings fastest. The part of the output that swings at that speed, or at a multiple of it, belongs to that input and gives S1. The slow part belongs to the others, and what is left gives ST. This is done once for each input.",
    read: "From 0 to 1, like Sobol indices. S1 = 0 means no effect alone. ST = 0 means no effect at all. There is no 95% interval, because there is only one sweep for each input.",
    data: "Runs from an eFAST sampling design, in the order of the design.",
    sobol: "S1 and ST estimate the same quantities as the Sobol indices.",
    references: [{ text: "Saltelli, Tarantola & Chan (1999)", doi: "10.1080/00401706.1999.10485594" }],
  },
  pce: {
    question: "How much of the output variance comes from each input, read from rows that you already have?",
    how: "PCE stands for polynomial chaos expansion. First, a polynomial of the inputs is fitted to your rows. It is built from terms that do not overlap: each term adds its own part to the variance, and that part is its coefficient squared. Adding the parts of the terms with one input, or with several, gives S1 and ST.",
    read: "From 0 to 1, like Sobol indices. The numbers are exact for the polynomial, not for your model. So the page also shows how well the polynomial predicts rows that it has not seen. A poor fit can still give numbers that look tidy.",
    data: "A random sample, with independent inputs and their ranges. The rows must fill the ranges. More inputs and a higher degree need more rows.",
    sobol: "S1 and ST are the Sobol indices of the fitted polynomial.",
    references: [{ text: "Sudret (2008)", doi: "10.1016/j.ress.2007.04.002" }],
  },
  shapley: {
    question: "How can the output variance be divided between the inputs, so that the parts add up to all of it?",
    how: "Part of the variance comes from one input alone, and part from groups of inputs that interact. The part of a group is split evenly between its members. The studio reads all parts from the same polynomial as PCE.",
    read: "From 0 to 1, and the values of all inputs add up to 1. 0 means that the input has no part in the variance of the polynomial. The sum is 1 even when the polynomial fits badly, so it says nothing about the fit.",
    data: "A random sample, with independent inputs and their ranges. The rows must fill the ranges, like for PCE.",
    sobol: "The value lies between S1 and ST. S1 leaves interactions out, and ST counts them in full for each input that takes part.",
    references: [
      { text: "Owen (2014)", doi: "10.1137/130936233" },
      { text: "Song, Nelson & Staum (2016)", doi: "10.1137/15M1048070" },
      { text: "SHAP values: Lundberg & Lee (2017)", url: "https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html" },
    ],
  },
  hdmr: {
    question: "How much of the output variance comes from each input, read from rows that you already have?",
    how: "HDMR stands for high-dimensional model representation. It writes the output as its mean, plus one curve for each input, plus one surface for each pair of inputs. The curves are fitted to your rows first. The surfaces then fit what the curves leave. Each curve and each surface has a share of the variance. S1 is the share of the curve of an input. ST adds the surfaces that the input takes part in.",
    read: "From 0 to 1, like Sobol indices. The numbers describe the curves and surfaces, not your model. An interaction of three or more inputs does not show, and a curve with many waves does not fit, because each curve has only 5 coefficients. The page shows how well the curves and surfaces match the rows that they were fitted to. This says nothing about other rows. When inputs move together, S1 holds only what the input does by itself, and ST also counts what it shares with the others. ST is then not a Sobol total and can fall below 0.",
    data: "A random sample with at least 26 rows, and the ranges of the inputs. Below 300 rows the numbers may be unstable, and the page says so. Inputs may move together, but none may follow exactly from the others. The Rust engine needs 25 rows for each pair of inputs, for example 375 rows for 6 inputs.",
    sobol: "With independent inputs, S1 and ST estimate the Sobol indices, without the interactions of three or more inputs.",
    references: [
      { text: "Li, Wang & Rabitz (2002)", doi: "10.1021/jp014567t" },
      { text: "Li et al. (2010)", doi: "10.1021/jp9096919" },
    ],
  },
  vkoga: {
    question: "How much of the output variance comes from each input, read from rows that you already have?",
    how: "VKOGA stands for vectorial kernel orthogonal greedy algorithm. It fits a smooth surface to your rows. The surface is a sum of bumps, all with the same width. The bumps are placed one by one, each on the row that the bumps so far cover least, up to 300. The width comes from your rows. The studio tries 10 widths and 14 amounts of smoothing, and keeps the pair with the smallest error on rows that were held out. S1 and ST then come from the surface.",
    read: "From 0 to 1, like Sobol indices. The numbers describe the surface, not your model. So the page shows the error on rows that the fit has not seen, next to the spread of the output. Above 0.5, the page warns that the numbers and their order can be wrong. This happens when the output has many waves, or when there are many inputs and few rows. The surface can hold interactions of any number of inputs.",
    data: "A random sample with at least 10 rows and 2 inputs, and the ranges of the inputs. The studio needs independent inputs. The Python package also handles dependent ones. Every output gets its own fit. In Python, all outputs of one call share the bumps and their width, so their numbers can differ a little. The time grows with the number of rows, and hardly with the number of inputs. The intervals start with a click, because every resample is a new fit.",
    sobol: "S1 and ST estimate the Sobol indices. In Python they are called S_TC and S_TU, because with dependent inputs they mean more.",
    references: [
      { text: "Hilhorst, Quicken, van de Vosse & Huberts (2024)", doi: "10.1002/cnm.3797" },
      { text: "Wirtz & Haasdonk (2013)", doi: "10.14658/PUPJ-DRNA-2013-Special_Issue-10" },
      { text: "Li et al. (2010)", doi: "10.1021/jp9096919" },
    ],
  },
  rank: {
    question: "How much of the output variance comes from each input alone, read from rows that you already have?",
    how: "The rows are sorted by one input. Then each output is compared with the output of the next row in that order. When the input matters, neighbours have similar outputs. The index is the mean product of these pairs, after the mean of the output is taken off, divided by the variance. The last row pairs with the first. Rows with equal values of the input keep their order in the table.",
    read: "From 0 to 1. Noise can push a value a little below 0. 0 means that the input explains nothing alone. An input that acts only together with others also gets about 0, because the index does not see interactions. When inputs move together, S1 also counts what an input shares with the others. Many equal values in an input make its index less reliable, because the order of the table then decides which rows pair.",
    data: "A random sample with at least 3 rows. Inputs may depend on each other. It does not use the ranges of the inputs and has no settings.",
    sobol: "S1 estimates the Sobol S1. There is no ST.",
    references: [
      { text: "Gamboa, Gremaud, Klein & Lagnoux (2022)", doi: "10.3150/21-BEJ1421" },
      { text: "Chatterjee (2021)", doi: "10.1080/01621459.2020.1758115" },
    ],
  },
  borgonovo: {
    question: "How much does the whole distribution of the output move when one input is known?",
    how: "The rows are cut into slices of one input. In each slice, a smooth curve shows how the output values are spread. delta is half the area between this curve and the curve of all rows, averaged over the slices.",
    read: "From 0 to 1. 0 means that knowing the input does not change the distribution of the output. For an input without effect, noise still pushes the curves apart, so with few rows its delta is above 0. For a strong input, delta comes out too low, so its interval can miss the true value.",
    data: "A random sample, with an output that takes continuous values. It does not use the ranges of the inputs.",
    sobol: "Sobol indices look at the variance only. delta looks at the whole distribution, so it also sees an input that changes the shape. The S1 next to it is the Sobol S1, estimated from the same slices.",
    references: [
      { text: "Borgonovo (2007)", doi: "10.1016/j.ress.2006.04.015" },
      { text: "Plischke, Borgonovo & Smith (2013)", doi: "10.1016/j.ejor.2012.11.047" },
    ],
  },
  pawn: {
    question: "How far apart are the output distributions with one input known and not known?",
    how: "The rows are cut into slices of one input. For each slice, a rising curve shows the share of rows below each output value. The largest vertical gap to the same curve of all rows is measured. PAWN is the median of these gaps.",
    read: "From 0 to 1. Near 0 means that in at least half of the slices, knowing the input hardly changes the distribution of the output. An effect in only a few slices hardly shows. The gap is a maximum, so noise pushes it up, and with few rows even an input without effect gets a value above 0.",
    data: "A random sample. It uses the ranges of the inputs to cut the slices.",
    sobol: "Like delta, PAWN looks at the whole distribution and not at the variance.",
    references: [
      { text: "Pianosi & Wagener (2015)", doi: "10.1016/j.envsoft.2015.01.004" },
      { text: "Pianosi & Wagener (2018)", doi: "10.1016/j.envsoft.2018.07.019" },
    ],
  },
  optimal_transport: {
    question: "How far does the distribution of the output move when one input is known, and how does it move?",
    how: "The rows are cut into slices of one input. For each slice, the studio finds the cheapest way to move the output values of all rows onto those of the slice. Moving a value costs the square of the distance. ot is this cost, averaged over the slices and divided by twice the variance. The cost has two parts that add up exactly. The advective part is the shift of the mean. The diffusive part is the change of the spread or the shape.",
    read: "From 0 to 1. 0 means that knowing the input does not change the distribution of the output. 1 means that the input alone sets the output. Noise also moves the values, so with few rows even an input without effect gets a value above 0. The noise floor shows how large it is: the ot of an extra input with random values. In the bars, the solid part is the advective part, the hatched part is the diffusive part, and the dotted line is the noise floor. The plot of the rows shows the same two parts under 'Shift and spread': the mean and the middle 80% of the output in each slice, against those of all rows.",
    data: "A random sample. It does not use the ranges of the inputs. The page of the method can also take all times of an output together, or all outputs. Each row is then one point with several coordinates, and the cost is that of moving the whole cloud of points. Each coordinate is first divided by its standard deviation, so all count the same. This needs a solver, so it starts with a click. The noise floor is higher there, because a cloud with many coordinates has more room to move.",
    sobol: "The advective part is half of the Sobol S1, estimated from the same slices. The diffusive part shows effects that S1 does not see.",
    references: [{ text: "Borgonovo, Figalli, Plischke & Savaré (2024)", doi: "10.1287/mnsc.2023.01796" }],
  },
  hsic: {
    question: "Does the output depend on this input at all, and how strongly?",
    how: "Every pair of rows is compared. Two rows count as alike in a variable when their values lie close together. Close is measured against the median distance between two values. When rows that are alike in the input are also alike in the output, the output depends on the input. R2 is the strength of this match, divided by the match that each of the two has with itself. T does the same with all inputs together, and then without this one. For p, the studio puts the output in 200 random orders and counts how often the match is as strong as in your table.",
    read: "R2 goes from 0 to 1. 0 means no dependence, but noise keeps R2 a little above 0. R2 is not a share of the variance, and the values of the inputs do not add up to 1. A small p, such as 0.005, means that a random order hardly ever matches as well as your table. A large p means that your rows do not show a dependence. It does not prove that there is none. The smallest possible p is 0.005, because there are 200 orders. The inputs are tested one by one, so with many inputs a few get a small p by chance alone.",
    data: "A random sample with at least 4 rows. Inputs may depend on each other, and the output may have few different values. The range of a uniform input does not change the numbers. The time grows with the square of the number of rows. Values that are almost equal, but not exactly, make the numbers less certain, and the page says so.",
    sobol: "Sobol indices look at the variance only. HSIC sees any form of dependence, also a change of the spread or the shape. A strong linear effect and a strong curved effect can have the same Sobol index and a different R2.",
    references: [
      { text: "Gretton, Bousquet, Smola & Schölkopf (2005)", doi: "10.1007/11564089_7" },
      { text: "Da Veiga (2015)", doi: "10.1080/00949655.2014.945932" },
    ],
  },
} satisfies Record<MethodKey, MethodHelp>;

/** With the help of Shapley, because many people know SHAP. */
export const SHAP_HELP =
  "Shapley effects are not SHAP values. A SHAP value explains one prediction of a model: how much one input contributes to the difference between that prediction and the average prediction. It has the unit of the output and can be negative. A Shapley effect describes the output over the whole range of the inputs: the share of its variance that belongs to one input. Both use the same rule from game theory to split a total.";

export const INTERVAL_HELP = [
  "± gives the distance from the value to the ends of its 95% interval. The interval comes from a bootstrap: the studio draws rows from your table at random, with repeats, until it has a table of the same size, and computes the index again. It does this many times. The interval holds the middle 95% of the results. For a sampling design, it draws whole groups of runs that belong together. For the rank method, it draws 80% of the rows without repeats and widens the result to match, because a repeated row would pair with itself.",
  "The interval shows how much a number depends on the runs that you happen to have. It does not show an error that all runs share. Examples are a bad fit in PCE, HDMR or VKOGA, and the upward push of noise on delta, PAWN and ot.",
  "When two inputs have intervals that overlap widely, the order of these inputs is not certain.",
  "When the interval reaches further to one side, the two distances stand above and below each other. The tooltip gives the two ends. You set the number of repeats in Settings. eFAST has no interval. HSIC has a p-value in its place.",
];

export const START_HELP = [
  "Sensitivity analysis asks how much each input matters for an output. Each method measures this in its own way, so the numbers of two methods can differ and both be right.",
  "S1, ST and Sh are shares of the output variance, so they can be compared between methods. mu*, delta, PAWN, ot and R2 each have their own scale.",
  "PCE, Shapley, HDMR, VKOGA, rank, Borgonovo, PAWN, optimal transport and HSIC work on a random sample. Sobol, Morris, Kucherenko and eFAST need the runs of their own sampling design. The studio makes these designs. It can also read a Sobol or eFAST design that was made elsewhere.",
  "The line Methods above the results opens the list of methods. A click turns a method on or off. Some methods start off. Turning it off stops its work. Finished results stay until the table or its settings change. Methods that cannot use the table are grey, with the reason below.",
  "Above the table stands how the studio takes the rows. A random sample can come from Monte Carlo, a Latin hypercube, a Sobol sequence or past runs. 'Generate a sampling design' also makes one, and starts on it.",
  "In a Sobol (Saltelli), Morris, Kucherenko or eFAST design, the rows belong together. The studio reads a Sobol or eFAST design that was made elsewhere, for example with SALib, when every row is there and in its original order. Its own method then uses the design. The other methods can use the two random parts of a Sobol design, A and B, and no part of an eFAST design. For an eFAST design with normal inputs, first set the distribution in the header of each column. The studio cannot use a Morris or Kucherenko design from elsewhere. It recognises most Morris tables. For the others, you set it with a click on the line.",
  "For results over time, end the column name with _t and the time, for example level_t10 and level_t20. The studio then shows one output, level, and you choose the time.",
];
