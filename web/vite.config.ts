import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import temml from "temml";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";
import { RUST_LICENCES } from "./src/site/rustLicences";

/**
 * Read the Python package version from the repository's pyproject.toml.
 *
 * The studio footer names the jaxgsa release it mirrors. Reading the version
 * here, at build time, keeps one source of truth: a release bumps
 * pyproject.toml only, and web/package.json never needs a hand edit.
 */
function jaxgsaVersion(): string {
  const pyproject = readFileSync(new URL("../pyproject.toml", import.meta.url), "utf8");
  const project = pyproject.split(/^\[project\]\s*$/m)[1]?.split(/^\[/m)[0] ?? "";
  const match = /^version\s*=\s*"([^"]+)"/m.exec(project);

  if (!match) {
    throw new Error("vite.config.ts: no [project] version found in ../pyproject.toml");
  }

  return match[1];
}

/** Serve the licence texts of the Rust engine beside the page, as its licences ask. */
function rustLicences(): Plugin {
  const files = RUST_LICENCES.map(({ source, path }) => ({ path, text: readFileSync(new URL(`../engines/rust/web/wasm/${source}`, import.meta.url)) }));

  return {
    name: "rust-licences",
    generateBundle() {
      for (const { path, text } of files) this.emitFile({ type: "asset", fileName: path, source: text });
    },
    configureServer(server) {
      for (const { path, text } of files) {
        server.middlewares.use(`/${path}`, (_, answer) => {
          answer.setHeader("Content-Type", `text/${path.endsWith(".html") ? "html" : "plain"}; charset=utf-8`);
          answer.end(text);
        });
      }
    },
  };
}

/** Turn a LaTeX formula into MathML, so that the page needs no maths library. A formula with a mistake stops the build. */
function equations(): Plugin {
  return {
    name: "equations",
    enforce: "pre",
    transform(code, id) {
      if (!id.endsWith(".tex")) return null;

      return { code: `export default ${JSON.stringify(temml.renderToString(code, { displayMode: true, throwOnError: true }))}`, map: null };
    },
  };
}

export default defineConfig(({ command }) => ({
  define: {
    __JAXGSA_VERSION__: JSON.stringify(jaxgsaVersion()),
  },
  // The repository is a GitHub Pages project site. Keep dev at `/`, while
  // production assets resolve below `/jaxgsa/` instead of `/assets`.
  base: process.env.VITE_BASE ?? (command === "build" ? "/jaxgsa/" : "/"),
  plugins: [react(), tailwindcss(), equations(), rustLicences()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  // The Rust engine lives next to the web app, in engines/rust/web.
  server: { fs: { allow: [".."] } },
  // jax-js loads parts of itself on demand, which the default worker format cannot do.
  worker: { format: "es" },
  test: {
    environment: "node",
    include: ["src/**/*.spec.ts"],
    testTimeout: 60_000,
    hookTimeout: 60_000,
  },
}));
