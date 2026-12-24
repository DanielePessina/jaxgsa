/** Runs the checks in a module worker, as the studio runs its calculations. */
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const done = (report: unknown) => Object.assign(window, { report });
worker.onmessage = ({ data }) => done(data);
worker.onerror = (event) => done({ checks: [], times: [], failure: event.message });
