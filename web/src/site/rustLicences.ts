/** The licence texts that must go with every copy of the Rust module. `vite.config.ts` puts them in the build. */
export const RUST_LICENCES = [
  { source: "Rust-NOTICE.txt", title: "Notice" },
  { source: "Rust-engine-LICENSE.txt", title: "Licence" },
  { source: "Rust-std-MIT.txt", title: "MIT" },
  { source: "Rust-std-Apache-2.0.txt", title: "Apache 2.0" },
  { source: "Rust-std-COPYRIGHT-library.html", title: "Third-party notices" },
].map((file) => ({ ...file, path: `licences/${file.source}` }));
