/** A LaTeX formula. The build turns it into MathML (`vite.config.ts`). */
declare module "*.tex" {
  const mathml: string;
  export default mathml;
}
