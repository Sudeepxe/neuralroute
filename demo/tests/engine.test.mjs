// The browser version must make the Python code's decisions.
// Run from the repository root: node --test demo/tests/engine.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { benchmark, expectedQuality, fixedRules, loadRouter, outage, predictAll, readRequests, repriced, route } from "../site/engine.js";
import { describeText } from "../site/guess.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const router = loadRouter(read("../site/data/router.json"));
const data = read("../site/data/requests.json");
const parity = read("parity.json");

const near = (actual, expected, what) =>
  assert.ok(Math.abs(actual - expected) < 1e-6, `${what}: ${actual} is not ${expected}`);
const picks = (indexes) => indexes.map((i) => i ?? "-").join("");
const predictions = (tests) => tests.map((t) => predictAll(router, t.request));

test("every forest has its 200 trees", () => {
  for (const m of router.models) assert.equal(m.forest.roots.length, 200, m.id);
});

test(`same decision, scores and reasons for ${parity.decisions.length} requests with limits`, () => {
  const seen = new Set();
  parity.decisions.forEach((expected, n) => {
    const [{ request }] = readRequests(router, [expected.request]);
    const [maxCost, maxLatency, minQuality] = expected.limits;
    const settings = { limits: { maxCost, maxLatency, minQuality } };
    const decision = route(router, request, predictAll(router, request), settings);
    assert.equal(decision.selected?.model.id ?? null, expected.selected, `request ${n}`);
    assert.equal(decision.fallback, expected.fallback, `request ${n}`);
    assert.equal(fixedRules(router, request, settings)?.model.id ?? null, expected.rules, `request ${n}, fixed rules`);
    if (expected.confidence === null) assert.equal(decision.confidence, null);
    else near(decision.confidence, expected.confidence, `request ${n} confidence`);
    decision.models.forEach((m, i) => {
      const [quality, cost, latency, failure, utility, excluded, formula] = expected.models[i];
      const what = `request ${n} ${m.model.id}`;
      for (const [name, value] of Object.entries({ quality, cost, latency, failure, utility })) near(m[name], value, `${what} ${name}`);
      near(expectedQuality(router, m.model, request), formula, `${what} formula`);
      assert.equal(m.excluded, excluded, what);
      seen.add(excluded);
    });
    seen.add(expected.fallback);
  });
  for (const reason of ["exceeds_max_cost", "exceeds_max_latency", "below_min_quality", "low_confidence", "no_eligible_candidates"]) {
    assert.ok(seen.has(reason), `the examples never cover ${reason}`);
  }
});

const tests = readRequests(router, data.test);
const predicted = predictions(tests);
for (const [name, { settings, policies }] of Object.entries(parity.benchmarks)) {
  test(`benchmark, ${name}: same choice for all ${tests.length} requests and same metrics`, () => {
    const actual = benchmark(repriced(router, "local-strong", settings.strong_price ?? 1), tests, predicted, {
      weights: { ...router.weights, cost: settings.cost ?? router.weights.cost, latency: settings.latency ?? router.weights.latency },
      threshold: settings.threshold,
    });
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(policies).sort());
    for (const [policy, expected] of Object.entries(policies)) {
      assert.equal(picks(actual[policy].picks), expected.picks, policy);
      for (const [metric, value] of Object.entries(expected)) {
        if (metric !== "picks") near(actual[policy][metric], value, `${policy} ${metric}`);
      }
    }
  });
}

const stream = readRequests(router, data.stream);
const streamPredicted = predictions(stream);
for (const { target, max_age: maxAge, policies } of parity.outages) {
  test(`outage of ${target}, errors kept ${maxAge ?? "forever"}: same choice for all ${stream.length} requests`, () => {
    const [start, end] = data.outage;
    const actual = outage(router, stream, streamPredicted, { target, maxAge, start, end, window: data.health_window, cooldown: data.cooldown });
    for (const [policy, expected] of Object.entries(policies)) {
      const rows = actual[policy];
      assert.equal(picks(rows.map((r) => r.index)), expected.picks, policy);
      assert.equal(rows.slice(start, end).filter((r) => !r.success).length, expected.failed_during, policy);
      near(rows.reduce((sum, r) => sum + r.quality, 0) / rows.length, expected.quality, policy);
    }
  });
}

test("the word rules read a task from text", () => {
  const cases = [
    ["Fix the bug in this Python function", "code", false],
    ["Return the customer's name and city as JSON", "structured_output", true],
    ["Summarize this article", "summarization", false],
    ["Solve 3x + 4 = 19", "math", false],
    ["Write a poem about rain", "creative", false],
    ["Compare these two plans and decide which is safer", "reasoning", false],
    ["What is the capital of Australia?", "qa", false],
    ["", "qa", false],
  ];
  for (const [text, task, structured] of cases) {
    const guess = describeText(text);
    assert.deepEqual([guess.task, guess.structured], [task, structured], text);
    assert.ok(guess.length >= 1);
  }
});
