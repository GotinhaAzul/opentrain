// The Plan page draws a step whose outcome was not seen as the server counts it (no browser, no server).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import ts from "typescript";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

const require = createRequire(import.meta.url);
const src = readFileSync(new URL("../src/pages/Plan.tsx", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(src, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 } });

function page(steps, done) {
  const plan = { id: "p", approved: true, goal: "Pick a voice", steps, progress: { done, steps: steps.length }, spent_usd: 0, estimate_usd: 0 };
  const mocks = {
    "../api": {}, "../App": { useApp: () => ({ plans: {}, savedPlan: () => {} }) }, "./Composer": {}, "./kit": {}, "../why": { whyInShort: (j) => j.error },
    "../ui": { money: (n) => "$" + n, dur: (n) => n + "s", useNow: () => 0 }, "../useResource": { useResource: () => ({ data: plan }) },
  };
  const exports = {};
  new Function("require", "exports", outputText)((name) => mocks[name] ?? require(name), exports);
  return renderToStaticMarkup(React.createElement(exports.PlanView, { sid: "s" }));
}

const check = "Its log ends in an error: FileNotFoundError: 'vllm-omni'";
const step = { id: "s1", kind: "command", label: "Bake-off", state: "succeeded", job_id: "j", check };

test("a step whose log ended in an error is not drawn as done until it is settled", () => {
  const html = page([{ ...step, verified: false }], 0);
  assert.match(html, /0 of 1 done/);
  assert.doesNotMatch(html, /st-done|✓/);
  assert.match(html, /title="ended, not checked"/);
  assert.match(html, /vllm-omni/);
});

test("once the agent counts it done it is drawn as done, the error still beside it", () => {
  const html = page([step], 1);
  assert.match(html, /1 of 1 done/);
  assert.match(html, /st-done/);
  assert.match(html, /vllm-omni/);
});
