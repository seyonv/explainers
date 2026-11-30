#!/usr/bin/env node
// Adds the progress gate (progress-gate.js) to every page that keeps progress in localStorage.
// Idempotent; publish.sh runs it. The hub gets its tag from hub-template.html.
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { join, relative, dirname } from "node:path";

const root = new URL(".", import.meta.url).pathname;
const skip = new Set(["node_modules", "katex", "tasks", "test", "launchd"]);
const pages = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
  e.name.startsWith(".") || skip.has(e.name) ? [] : e.isDirectory() ? pages(join(dir, e.name)) : e.name.endsWith(".html") ? [join(dir, e.name)] : []);

let added = 0;
for (const f of pages(root)) {
  if (dirname(f) === root.replace(/\/$/, "")) continue;
  const html = readFileSync(f, "utf8");
  if (!html.includes("localStorage") || html.includes("progress-gate.js") || !html.includes("<head>")) continue;
  const src = join(relative(dirname(f), root) || ".", "progress-gate.js");
  writeFileSync(f, html.replace("<head>", `<head><script src="${src}"></script>`));
  added++;
}
if (added) console.log(`progress gate: added to ${added} page(s)`);
