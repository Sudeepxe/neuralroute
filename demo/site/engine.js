// NeuralRoute's decision code in JavaScript. It follows src/neuralroute: features/, models/,
// routing/, inference/health.py and evaluation/. demo/tests/engine.test.mjs requires it to
// make the same decisions as the Python code.

const STRUCTURED_PENALTY = 0.06;
const AMBIGUITY_PENALTY = 0.15;
const MULTI_STEP_PENALTY = { cheap: 0.1, balanced: 0.04, strong: 0.01 };
const HIGH_STAKES = new Set(["code", "math", "reasoning"]);
const TIERS = ["cheap", "balanced", "strong"];
const LEAF = 255;

const clip = (v) => Math.min(1, Math.max(0, v));
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

// ---- Quality prediction -----------------------------------------------------

const bytes = (base64) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

/** Rebuild the trees. Nodes are stored depth first, so a node's left child is the next
 *  node, and its right child is the first one after the left subtree. */
function unpackForest({ features, numbers }) {
  const feature = bytes(features);
  const raw = new DataView(bytes(numbers).buffer);
  const number = Float64Array.from(feature, (_, i) => raw.getFloat32(4 * i, true));
  const right = new Uint32Array(feature.length);
  const roots = [];
  const waiting = []; // nodes whose right child has not been reached yet
  let next = "root";
  for (let i = 0; i < feature.length; i++) {
    if (next === "root") roots.push(i);
    else if (next === "right") right[waiting.pop()] = i;
    if (feature[i] !== LEAF) {
      waiting.push(i);
      next = "left";
    } else next = waiting.length ? "right" : "root";
  }
  return { feature, number, right, roots };
}

/** Mean prediction of the trees, and how much they disagree. */
function predict({ feature, number, right, roots }, x) {
  const votes = roots.map((node) => {
    while (feature[node] !== LEAF) node = x[feature[node]] <= number[node] ? node + 1 : right[node];
    return number[node];
  });
  const average = mean(votes);
  return { mean: clip(average), std: Math.sqrt(mean(votes.map((v) => (v - average) ** 2))) };
}

export function loadRouter(data) {
  return { ...data, models: data.models.map((m) => ({ ...m, forest: unpackForest(m) })) };
}

/** Predictions depend only on the request, so they can be reused when settings change. */
export function predictAll(router, request) {
  const values = {
    length_tokens: request.length,
    requested_output_tokens: request.output,
    difficulty: request.difficulty,
    ambiguity: request.ambiguity,
    num_instructions: request.instructions,
    multi_step: Number(request.multiStep),
    requires_structured_output: Number(request.structured),
    [request.task === "structured_output" ? "is_structured_output_task" : `is_${request.task}`]: 1,
  };
  // scikit-learn compares 32-bit floats.
  const x = Float32Array.from(router.features, (name) => values[name] ?? 0);
  return router.models.map((m) => predict(m.forest, x));
}

// ---- Simulator formulas -------------------------------------------------------

/** What the simulator gives on average, before random noise. */
export function expectedQuality(router, model, request) {
  let quality = model.quality[router.tasks.indexOf(request.task)];
  quality -= model.difficulty_sensitivity * request.difficulty;
  quality -= AMBIGUITY_PENALTY * request.ambiguity * model.difficulty_sensitivity;
  if (request.multiStep) quality -= MULTI_STEP_PENALTY[model.tier];
  if (request.structured && model.tier === "cheap") quality -= STRUCTURED_PENALTY;
  return clip(quality);
}

export function costAndLatency(model, request) {
  return {
    cost: (request.length / 1000) * model.cost_input + (request.output / 1000) * model.cost_output,
    latency: model.latency_base + model.latency_per_token * (request.length + request.output),
  };
}

export function repriced(router, id, factor) {
  const change = (m) => ({ ...m, cost_input: m.cost_input * factor, cost_output: m.cost_output * factor });
  return { ...router, models: router.models.map((m) => (m.id === id ? change(m) : m)) };
}

// ---- Routing --------------------------------------------------------------------

const utility = (w, quality, cost, latency, failure) =>
  quality - w.cost * cost - w.latency * latency - w.failure * failure;

function failureProbability(model, health) {
  if (!health || health.size < 5) return model.failure;
  return 0.5 * model.failure + 0.5 * health.errorRate;
}

function exclusion({ quality, cost, latency }, limits, health) {
  if (health?.open) return "circuit_open";
  if (limits.maxCost != null && cost > limits.maxCost) return "exceeds_max_cost";
  if (limits.maxLatency != null && latency > limits.maxLatency) return "exceeds_max_latency";
  if (limits.minQuality != null && quality < limits.minQuality) return "below_min_quality";
  return null;
}

function scoreModels(router, request, qualities, { weights = router.weights, limits = {}, health = [] }) {
  return router.models.map((model, i) => {
    const { cost, latency } = costAndLatency(model, request);
    const quality = qualities[i];
    const failure = failureProbability(model, health[i]);
    return {
      model, index: i, quality, cost, latency, failure,
      utility: utility(weights, quality, cost, latency, failure),
      excluded: exclusion({ quality, cost, latency }, limits, health[i]),
    };
  });
}

const eligibleOnly = (scores) => scores.filter((s) => !s.excluded);
const best = (scores, key) => scores.reduce((a, b) => (key(b) > key(a) ? b : a));

/** The learned policy. `selected` is null when no model meets the limits. */
export function route(router, request, predictions, settings = {}) {
  const models = scoreModels(router, request, predictions.map((p) => p.mean), settings);
  const eligible = eligibleOnly(models);
  if (!eligible.length) return { models, selected: null, best: null, confidence: null, fallback: "no_eligible_candidates" };
  const top = best(eligible, (s) => s.utility);
  const confidence = clip(1 - predictions[top.index].std / router.confidence_scale);
  const unsure = confidence < (settings.threshold ?? router.threshold);
  const selected = unsure ? best(eligible, (s) => TIERS.indexOf(s.model.tier)) : top;
  return { models, selected, best: top, confidence, fallback: unsure ? "low_confidence" : null };
}

const formulaScores = (router, request, settings) =>
  scoreModels(router, request, router.models.map((m) => expectedQuality(router, m, request)), settings);

/** The hand-written policy: difficulty and task decide the tier. */
export function fixedRules(router, request, settings = {}) {
  const eligible = eligibleOnly(formulaScores(router, request, settings));
  let difficulty = request.difficulty;
  if (HIGH_STAKES.has(request.task)) difficulty += 0.15;
  if (request.structured) difficulty += 0.05;
  const start = difficulty < 0.3 ? 0 : difficulty < 0.65 ? 1 : 2;
  const order = [...TIERS.slice(start), ...TIERS.slice(0, start)];
  for (const tier of order) {
    const found = eligible.find((s) => s.model.tier === tier);
    if (found) return found;
  }
  return null;
}

// ---- Benchmark --------------------------------------------------------------------

/** Rows of requests.json: eight request fields, then quality, latency and status per model. */
export function readRequests(router, rows) {
  return rows.map(([task, difficulty, length, output, ambiguity, instructions, multiStep, structured, ...rest]) => ({
    request: { task: router.tasks[task], difficulty, length, output, ambiguity, instructions, multiStep: !!multiStep, structured: !!structured },
    outcomes: router.models.map((_, i) => ({ quality: rest[3 * i], latency: rest[3 * i + 1], success: rest[3 * i + 2] === 0 })),
  }));
}

/** A failed call is charged for its input only. */
function outcomeCost(model, request, outcome) {
  return outcome.success ? costAndLatency(model, request).cost : (request.length / 1000) * model.cost_input;
}

/** Same method as NumPy: linear between the two nearest values. */
function percentile(values, q) {
  const sorted = Float64Array.from(values).sort();
  const at = q * (sorted.length - 1);
  const low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (at - low);
}

/** Replay recorded outcomes for five policies under the given settings. */
export function benchmark(router, tests, predictions, settings = {}) {
  const weights = settings.weights ?? router.weights;
  const runs = Object.fromEntries(["cheapest", "static_rule", "neuralroute", "always_strong", "oracle"].map((p) => [p, []]));
  tests.forEach(({ request, outcomes }, n) => {
    const results = outcomes.map((o, i) => {
      const cost = outcomeCost(router.models[i], request, o);
      return { ...o, index: i, cost, utility: utility(weights, o.quality, cost, o.latency, o.success ? 0 : 1) };
    });
    const top = best(results, (r) => r.utility);
    const decision = route(router, request, predictions[n], settings);
    const choices = {
      cheapest: best(router.models.map((m, i) => ({ index: i, cost: costAndLatency(m, request).cost })), (c) => -c.cost).index,
      static_rule: fixedRules(router, request, settings).index,
      neuralroute: decision.selected.index,
      always_strong: router.models.findIndex((m) => m.tier === "strong"),
      oracle: top.index,
    };
    for (const [policy, index] of Object.entries(choices)) {
      const fallback = policy === "neuralroute" && decision.fallback !== null;
      runs[policy].push({ ...results[index], fallback, regret: Math.max(0, top.utility - results[index].utility) });
    }
  });
  return Object.fromEntries(Object.entries(runs).map(([policy, rows]) => [policy, {
    picks: rows.map((r) => r.index),
    quality: mean(rows.map((r) => r.quality)),
    cost: mean(rows.map((r) => r.cost)),
    p50: percentile(rows.map((r) => r.latency), 0.5),
    p95: percentile(rows.map((r) => r.latency), 0.95),
    regret: mean(rows.map((r) => r.regret)),
    success: mean(rows.map((r) => Number(r.success))),
    fallback: mean(rows.map((r) => Number(r.fallback))),
  }]));
}

// ---- Outage -------------------------------------------------------------------------

/** Recent calls of one model, and its circuit breaker. Time is counted in seconds. */
class Health {
  constructor({ window, cooldown, maxAge }) {
    Object.assign(this, { window, cooldown, maxAge, wait: cooldown, calls: [], inARow: 0, openedAt: null });
  }

  /** Open: no calls. Once the wait is over, the next call is a test of the model. */
  isOpen(now) {
    return this.openedAt !== null && now - this.openedAt < this.wait;
  }

  record(now, success) {
    this.calls.push({ now, success });
    if (this.calls.length > this.window) this.calls.shift();
    if (success) {
      Object.assign(this, { inARow: 0, wait: this.cooldown, openedAt: null });
      return;
    }
    this.inARow++;
    if (this.openedAt !== null) {
      if (this.isOpen(now)) return;
      this.wait = Math.min(this.wait * 2, 60);
      this.openedAt = now;
    } else if (this.inARow >= 5) this.openedAt = now;
  }

  snapshot(now) {
    if (this.maxAge != null) this.calls = this.calls.filter((c) => c.now >= now - this.maxAge);
    const failed = this.calls.filter((c) => !c.success).length;
    return { size: this.calls.length, errorRate: this.calls.length ? failed / this.calls.length : 0, open: this.isOpen(now) };
  }
}

/** One request per second. During the outage, every call to `target` fails with a timeout. */
export function outage(router, stream, predictions, { target, maxAge = null, start, end, window, cooldown }) {
  const policies = {
    neuralroute: (request, n, health) => route(router, request, predictions[n], { health }).selected,
    static_rule: (request, n, health) => fixedRules(router, request, { health }),
  };
  return Object.fromEntries(Object.entries(policies).map(([name, decide]) => {
    const health = router.models.map(() => new Health({ window, cooldown, maxAge }));
    const rows = stream.map(({ request, outcomes }, n) => {
      const now = n + 1;
      const selected = decide(request, n, health.map((h) => h.snapshot(now)));
      if (!selected) return { index: null, success: false, quality: 0 };
      const index = selected.index;
      const down = router.models[index].id === target && n >= start && n < end;
      const { success, quality } = down ? { success: false, quality: 0 } : outcomes[index];
      health[index].record(now, success);
      return { index, success, quality };
    });
    return [name, rows];
  }));
}
