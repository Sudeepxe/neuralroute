import { el, heatmap, ranges, scatter, table, timeline } from "./charts.js";
import { benchmark, expectedQuality, fixedRules, loadRouter, outage, predictAll, readRequests, repriced, route } from "./engine.js";
import { describeText } from "./guess.js";

const $ = (id) => document.getElementById(id);
const p = (className, ...content) => el("p", { class: className }, ...content);
const percent = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const score = (v) => v.toFixed(3).replace(/^-(0\.000)$/, "$1");
const dollars = (v) => `$${v < 0.001 ? v.toFixed(5) : v.toFixed(4)}`;
const perThousand = (v) => `$${(v * 1000).toFixed(2)}`;
const seconds = (v) => `${v.toFixed(2)} s`;

const TASKS = {
  qa: "Question", code: "Code", math: "Math", reasoning: "Reasoning",
  structured_output: "Structured output", creative: "Creative", summarization: "Summary",
};
const TIERS = { cheap: "Cheap", balanced: "Balanced", strong: "Strong" };
const POLICIES = {
  cheapest: "Always cheapest", static_rule: "Fixed rules", neuralroute: "NeuralRoute",
  always_strong: "Always strongest", oracle: "Oracle",
};
const DEFAULTS = { difficulty: 0.5, length: 200, output: 180, ambiguity: 0.2, instructions: 1, multiStep: false, structured: false };
const NO_LIMITS = { maxCost: "", maxLatency: "", minQuality: "" };
const COSTS = { "": "No limit", 0.01: "$0.01", 0.005: "$0.005", 0.002: "$0.002", 0.0005: "$0.0005" };
const WAITS = { "": "No limit", 2: "2 s", 1: "1 s", 0.5: "0.5 s" };
const QUALITIES = { "": "No limit", 0.5: "0.5", 0.7: "0.7", 0.8: "0.8" };
const DIFFICULTIES = Array.from({ length: 21 }, (_, i) => i / 20);

// The prompts and their difficulty were written for this demo. The hard coding request has the
// numbers of the example in the project README.
const SAMPLES = {
  code: { name: "A hard coding request", prompt: "Find the race condition in this payment service, then rewrite it without locks. [service.py attached]", task: "code", difficulty: 0.8 },
  easy: { name: "An easy question", prompt: "What is the capital of Australia?", task: "qa", difficulty: 0.05, length: 9, output: 30 },
  summary: { name: "A long, simple summary", prompt: "Summarize these meeting notes in five bullet points. [notes attached]", task: "summarization", difficulty: 0, length: 3000 },
  budget: { name: "The hard coding request, for half a cent", prompt: "Find the race condition in this payment service, then rewrite it without locks. [service.py attached]", task: "code", difficulty: 0.8, limits: { maxCost: 0.005 } },
  unsure: { name: "A request the router is unsure about", prompt: "Turn this product page into JSON with a name, price and stock level for every item. [page attached]", task: "structured_output", difficulty: 0.5, length: 600, structured: true },
  impossible: { name: "Limits that no model can meet", prompt: "Prove that the square root of 2 is irrational, then generalise the proof to every prime.", task: "math", difficulty: 0.7, length: 40, output: 400, multiStep: true, limits: { maxLatency: 1, minQuality: 0.7 } },
};

let router;
let data;
let results;

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function fill(select, options, chosen) {
  select.replaceChildren(...options.map(([value, name]) => el("option", { value }, name)));
  select.value = String(chosen);
}
// Numeric keys of an object are listed first and in ascending order, so sort limits by size.
const limitOptions = (options) => Object.entries(options).sort(([a], [b]) => (a === "" ? -1 : b === "" ? 1 : b - a));
const number = (id) => ($(id).value === "" ? null : Number($(id).value));
const facts = (entries) =>
  el("dl", { class: "facts" }, ...entries.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value))));
const outcome = (kind, ...content) => el("div", { class: `outcome ${kind}` }, el("p", {}, ...content));

// ---- Route a request ------------------------------------------------------------

const WHOLE_NUMBERS = { length: "Length", output: "Expected answer length", instructions: "Number of instructions" };

/** The request in the form, or the reason it cannot be used. */
function readForm() {
  for (const [id, name] of Object.entries(WHOLE_NUMBERS)) {
    const { max } = $(id);
    const value = Number($(id).value);
    if (!Number.isInteger(value) || value < 1 || value > Number(max)) {
      return { problem: `${name} must be a whole number from 1 to ${Number(max).toLocaleString("en")}.` };
    }
  }
  return {
    request: {
      task: $("task").value, difficulty: number("difficulty"), length: number("length"), output: number("output"),
      ambiguity: number("ambiguity"), instructions: number("instructions"),
      multiStep: $("multi-step").checked, structured: $("structured").checked,
    },
    limits: { maxCost: number("max-cost"), maxLatency: number("max-latency"), minQuality: number("min-quality") },
  };
}

function writeForm(request, limits) {
  for (const id of ["task", "difficulty", "length", "output", "ambiguity", "instructions"]) $(id).value = request[id];
  $("multi-step").checked = request.multiStep;
  $("structured").checked = request.structured;
  if (limits) {
    $("max-cost").value = limits.maxCost;
    $("max-latency").value = limits.maxLatency;
    $("min-quality").value = limits.minQuality;
  }
}

function reasonFor(excluded, { cost, latency, quality }, limits) {
  return {
    exceeds_max_cost: `costs ${dollars(cost)}, above your limit of $${limits.maxCost}`,
    exceeds_max_latency: `takes ${seconds(latency)}, longer than your limit of ${limits.maxLatency} s`,
    below_min_quality: `predicted quality of ${quality.toFixed(2)} is below your limit of ${limits.minQuality}`,
  }[excluded];
}

function explain(decision, limits) {
  const { models, selected, best, fallback } = decision;
  const out = models.filter((m) => m.excluded);
  const excluded = out.length
    ? ` Ruled out: ${out.map((m) => `${m.model.id} (${reasonFor(m.excluded, m, limits)})`).join("; ")}.` : "";
  if (!selected) return outcome("bad", `Every model breaks a limit, so the router picks nothing instead of ignoring one.${excluded}`);
  if (fallback) {
    const same = selected === best;
    return outcome("unsure", `The trees disagree about ${best.model.id}, which has the best score. Below ${percent(router.threshold)} confidence, the router uses the strongest allowed model${same ? ", which is the same one here" : ""}.${excluded}`);
  }
  const others = models.filter((m) => !m.excluded && m !== selected).sort((a, b) => b.utility - a.utility);
  if (!others.length) return outcome("good", `It is the only model within your limits.${excluded}`);
  const next = others[0];
  const strongest = models.at(-1);
  let why;
  if (next.quality > selected.quality) {
    why = `${next.model.id} would probably answer better (${next.quality.toFixed(2)} against ${selected.quality.toFixed(2)}), but not by enough to justify its extra cost and wait.`;
  } else if (selected === strongest) {
    why = `Its predicted quality is ${(selected.quality - next.quality).toFixed(2)} higher than ${next.model.id}'s, which outweighs the extra cost and wait.`;
  } else {
    why = `It has the best balance of quality, cost and wait. ${next.model.id} comes second.`;
  }
  return outcome("good", `${why}${excluded}`);
}

const PARTS = [["utility", "Score that remains"], ["latency", "Taken by latency"], ["cost", "Taken by cost"], ["failure", "Taken by failure risk"]];

function scoreBar(m) {
  const w = router.weights;
  const sizes = { utility: Math.max(0, m.utility), latency: w.latency * m.latency, cost: w.cost * m.cost, failure: w.failure * m.failure };
  const bar = el("div", { class: "stack", "aria-hidden": "true" });
  for (const [part] of PARTS) {
    const piece = el("i", { class: `s-${part}` });
    piece.style.width = `${Math.min(1, sizes[part]) * 100}%`;
    bar.append(piece);
  }
  return bar;
}

function renderDecision({ request, limits }) {
  const start = performance.now();
  const decision = route(router, request, predictAll(router, request), { limits });
  const ms = performance.now() - start;
  const rules = fixedRules(router, request, { limits });
  const { selected, models } = decision;
  const parts = [
    p("kicker", selected ? "NeuralRoute picks" : "No model qualifies"),
    p("pick", selected ? selected.model.id : "None"),
    explain(decision, limits),
  ];
  if (selected) {
    parts.push(facts([
      ["Confidence", percent(decision.confidence)], ["Cost", dollars(selected.cost)],
      ["Latency", seconds(selected.latency)], ["Fixed rules pick", rules.model.id.replace("local-", "")],
    ]));
  }
  parts.push(
    p("kicker", "How each model scores"),
    el("div", { class: "legend" }, ...PARTS.map(([part, name]) => el("span", {}, el("i", { class: `box s-${part}` }), name))),
    el("ul", { class: "scores" }, ...models.map((m) => el("li", m.excluded ? { class: "out" } : {},
      el("p", { class: "title" }, el("b", {}, m.model.id), el("span", {}, m.excluded ? "ruled out" : `score ${score(m.utility)}`)),
      scoreBar(m),
      p("detail", `Predicted quality ${m.quality.toFixed(2)}, simulator's average ${expectedQuality(router, m.model, request).toFixed(2)} · ${dollars(m.cost)} · ${seconds(m.latency)} · ${percent(m.failure, 1)} failure risk`)))),
  );
  if (request.length > router.longest_trained) {
    parts.push(p("hint", `This request is longer than any in training (${router.longest_trained} tokens), so its quality predictions are less reliable.`));
  }
  parts.push(p("hint", `Score = quality − ${router.weights.cost} × cost − ${router.weights.latency} × seconds − ${router.weights.failure} × failure risk. Decided in your browser in ${ms < 0.1 ? "under 0.1" : ms.toFixed(1)} ms.`));
  $("decision").replaceChildren(...parts);
}

function renderMap({ request, limits }) {
  const names = Object.entries(TASKS);
  const decisions = names.map(([task]) => DIFFICULTIES.map((difficulty) => {
    const r = { ...request, task, difficulty };
    return route(router, r, predictAll(router, r), { limits });
  }));
  heatmap($("map-chart"), {
    label: "Model chosen for each task and difficulty",
    axis: "Difficulty",
    columns: DIFFICULTIES,
    marker: { row: names.findIndex(([task]) => task === request.task), column: Math.round(request.difficulty * 20) },
    rows: names.map(([, name], r) => ({
      name,
      cells: decisions[r].map(({ selected, fallback }, c) => ({
        className: `m-${selected?.model.tier ?? "none"}`,
        fallback: fallback === "low_confidence",
        value: selected ? TIERS[selected.model.tier] : "No model allowed",
        label: `${name}, difficulty ${DIFFICULTIES[c].toFixed(2)}${fallback === "low_confidence" ? ", unsure" : ""}`,
      })),
    })),
    onPick(row, column) {
      $("task").value = names[row][0];
      $("difficulty").value = DIFFICULTIES[column];
      $("sample").value = "";
      renderRoute();
    },
  });
  $("map-table").replaceChildren(table(["Task", ...DIFFICULTIES.map((d) => d.toFixed(2))],
    names.map(([, name], r) => [name, ...decisions[r].map((d) => (d.selected ? TIERS[d.selected.model.tier] : "None") + (d.fallback === "low_confidence" ? " (unsure)" : ""))])));
}

function renderRoute() {
  for (const id of ["difficulty", "ambiguity"]) $(`${id}-value`).textContent = Number($(id).value).toFixed(2);
  const form = readForm();
  if (form.problem) {
    $("decision").replaceChildren(p("kicker", "Check the request"), outcome("bad", form.problem));
    return;
  }
  renderDecision(form);
  renderMap(form);
}

function chooseSample(id) {
  const { name, prompt, limits, ...request } = SAMPLES[id];
  $("sample").value = id;
  $("prompt").value = prompt;
  writeForm({ ...DEFAULTS, ...request }, { ...NO_LIMITS, ...limits });
  $("guess").textContent = "The settings below were written by hand for this example.";
  renderRoute();
}

function readPrompt() {
  const text = $("prompt").value;
  $("sample").value = "";
  if (!text.trim()) {
    $("guess").textContent = "Write a request, or set the task and length yourself.";
    return;
  }
  const guess = describeText(text);
  $("task").value = guess.task;
  $("structured").checked = guess.structured;
  $("length").value = guess.length;
  $("guess").textContent = `Guessed from your words: ${TASKS[guess.task].toLowerCase()}, about ${guess.length} ${guess.length === 1 ? "token" : "tokens"}. Correct it below if it's wrong, and set the difficulty.`;
  renderRoute();
}

function startRoute() {
  fill($("sample"), [["", "My own request"], ...Object.entries(SAMPLES).map(([id, s]) => [id, s.name])], "");
  fill($("task"), Object.entries(TASKS), "qa");
  fill($("max-cost"), limitOptions(COSTS), "");
  fill($("max-latency"), limitOptions(WAITS), "");
  fill($("min-quality"), limitOptions(QUALITIES), "");
  $("trained-on").textContent = router.trained_on.toLocaleString("en");
  $("longest").textContent = router.longest_trained;
  $("route-form").addEventListener("submit", (e) => e.preventDefault());
  $("route-form").addEventListener("input", ({ target }) => {
    if (target.id === "prompt") readPrompt();
    else if (target.id === "sample") {
      if (target.value) chooseSample(target.value);
    } else renderRoute();
  });
  const typed = $("prompt").value.trim(); // typed while the data was loading
  chooseSample("code");
  if (typed) {
    writeForm({ ...DEFAULTS, task: "qa" }, NO_LIMITS);
    $("prompt").value = typed;
    readPrompt();
  }
}

// ---- Cost and quality ---------------------------------------------------------------

const PRESETS = {
  published: { name: "Published settings", cost: 2, latency: 0.15, price: 1, fallback: "strongest" },
  cost: { name: "Cut costs", cost: 25, latency: 0.15, price: 1, fallback: "strongest" },
  speed: { name: "Answer fast", cost: 2, latency: 0.6, price: 1, fallback: "strongest" },
  discount: { name: "Strong model 85% off", cost: 2, latency: 0.15, price: 0.15, fallback: "strongest" },
};
let tests;
let testPredictions;
let publishedRun;

function chooseTradeoff({ cost, latency, price, fallback }) {
  $("cost-weight").value = cost;
  $("latency-weight").value = latency;
  $("strong-price").value = price;
  $("fallback").value = fallback;
  renderTradeoff();
}

function runBenchmark(cost, latency, price, threshold) {
  return benchmark(repriced(router, "local-strong", price), tests, testPredictions,
    { weights: { ...router.weights, cost, latency }, threshold });
}

const compare = (difference, better, worse) => `${Math.abs(difference).toFixed(3)} ${difference >= 0 ? better : worse}`;

function renderTradeoff() {
  const chosen = { cost: number("cost-weight"), latency: number("latency-weight"), price: number("strong-price"), fallback: $("fallback").value };
  const preset = Object.entries(PRESETS).find(([, s]) => Object.keys(chosen).every((k) => s[k] === chosen[k]))?.[0];
  for (const input of document.querySelectorAll("#preset input")) input.checked = input.value === preset;

  const run = runBenchmark(chosen.cost, chosen.latency, chosen.price, chosen.fallback === "strongest" ? router.threshold : 0);
  const { neuralroute: nr, static_rule: rules, always_strong: strong } = run;
  const saving = 1 - nr.cost / strong.cost;
  const costText = `at ${percent(Math.abs(saving))} ${saving >= 0 ? "lower" : "higher"} cost`;
  $("tradeoff-text").textContent =
    `With these settings, NeuralRoute scores ${score(nr.quality)} and costs ${perThousand(nr.cost)} per 1,000 requests. That is ${compare(nr.quality - rules.quality, "better", "worse")} than fixed rules, and ${compare(nr.quality - strong.quality, "better", "worse")} than always using the strongest model, ${costText}.`;

  const names = Object.entries(POLICIES);
  const point = (id, r) => ({ x: r.cost * 1000, y: r.quality, text: `quality ${score(r.quality)}, ${perThousand(r.cost)} per 1,000` });
  const moved = preset !== "published";
  scatter($("cost-chart"), {
    label: "Mean quality against cost for each policy",
    axis: "Cost per 1,000 requests",
    xTicks: [0, 5, 10, 15], yTicks: [0.2, 0.4, 0.6, 0.8, 1],
    points: [
      ...(moved ? [{ ...point("neuralroute", publishedRun.neuralroute), name: "NeuralRoute, published settings", label: "Published", className: "hollow" }] : []),
      ...[...names.filter(([id]) => id !== "neuralroute"), ["neuralroute", POLICIES.neuralroute]].map(([id, name]) => ({
        ...point(id, run[id]), name, label: name,
        className: `${id === "neuralroute" ? "fill-b" : id === "oracle" ? "fill-muted" : "fill-a"} ring`,
      })),
    ],
  });
  ranges($("latency-chart"), {
    label: "Median and 95th percentile latency for each policy",
    axis: "Simulated latency",
    ticks: [0, 0.5, 1, 1.5, 2, 2.5],
    items: names.map(([id, name]) => ({ name, strong: id === "neuralroute", low: run[id].p50, high: run[id].p95, lowText: seconds(run[id].p50), highText: seconds(run[id].p95) })),
  });
  const share = (r) => router.models.map((_, i) => percent(r.picks.filter((x) => x === i).length / r.picks.length)).join(" / ");
  $("tradeoff-table").replaceChildren(table(
    ["Policy", "Quality", "Cost per 1,000", "Regret", "Median wait", "95% wait within", "Cheap / balanced / strong"],
    names.map(([id, name]) => [name, score(run[id].quality), perThousand(run[id].cost), score(run[id].regret), seconds(run[id].p50), seconds(run[id].p95), share(run[id])])));
}

function startTradeoff() {
  tests = readRequests(router, data.test);
  testPredictions = tests.map((t) => predictAll(router, t.request));
  publishedRun = runBenchmark(router.weights.cost, router.weights.latency, 1, router.threshold);
  for (const node of document.querySelectorAll(".test-count")) node.textContent = tests.length;
  $("preset").append(...Object.entries(PRESETS).map(([value, { name }]) =>
    el("label", {}, el("input", { type: "radio", name: "preset", value }), el("span", {}, name))));
  fill($("cost-weight"), [[0, "0: ignore cost"], [2, "2: published"], [10, "10"], [25, "25"], [50, "50"]], 2);
  fill($("latency-weight"), [[0, "0: ignore latency"], [0.15, "0.15: published"], [0.3, "0.3"], [0.6, "0.6"]], 0.15);
  fill($("strong-price"), [[1, "Full price"], [0.5, "50% off"], [0.15, "85% off"]], 1);
  fill($("fallback"), [["strongest", "Use the strongest model"], ["score", "Trust the best score"]], "strongest");
  $("tradeoff-form").addEventListener("submit", (e) => e.preventDefault());
  $("tradeoff-form").addEventListener("change", ({ target }) => {
    if (target.name === "preset") chooseTradeoff(PRESETS[target.value]);
    else renderTradeoff();
  });
  renderTradeoff();
}

// ---- Outage -----------------------------------------------------------------------------

const STEP = 100;
let stream;
let streamPredictions;

function renderOutage() {
  const target = $("outage-model").value;
  const maxAge = number("max-age");
  const [start, end] = data.outage;
  const index = router.models.findIndex((m) => m.id === target);
  const run = outage(router, stream, streamPredictions, { target, maxAge, start, end, window: data.health_window, cooldown: data.cooldown });
  const shareOf = (rows) => rows.filter((r) => r.index === index).length / rows.length;
  const shares = (rows) => Array.from({ length: rows.length / STEP }, (_, i) => shareOf(rows.slice(i * STEP, (i + 1) * STEP)));
  const [nr, rules] = [shares(run.neuralroute), shares(run.static_rule)];
  const interval = (i) => `Requests ${(i * STEP + 1).toLocaleString("en")} to ${((i + 1) * STEP).toLocaleString("en")}`;

  $("outage-chart-title").textContent = `Share of requests sent to ${target}`;
  timeline($("outage-chart"), {
    label: `Share of requests sent to ${target} over time, for NeuralRoute and fixed rules`,
    axis: "Request number, one per second",
    step: STEP, shaded: [start, end], ticks: [0, 0.25, 0.5, 0.75, 1], xTicks: [0, 1000, 2000, 3000],
    series: [{ id: "a", values: nr }, { id: "b", values: rules }],
    describeStep: (i) => [`${percent(nr[i])} NeuralRoute, ${percent(rules[i])} fixed rules`, interval(i)],
  });
  $("outage-table").replaceChildren(table(["Requests", "NeuralRoute", "Fixed rules"],
    nr.map((v, i) => [interval(i).replace("Requests ", ""), percent(v), percent(rules[i])])));

  const failed = (rows) => rows.slice(start, end).filter((r) => !r.success).length;
  const before = shareOf(run.neuralroute.slice(0, start));
  const after = shareOf(run.neuralroute.slice(end, end + 300));
  const never = before === 0;
  $("outage-result").replaceChildren(
    facts([
      ["NeuralRoute, failed during outage", `${failed(run.neuralroute)} of ${end - start}`],
      ["Fixed rules, failed during outage", `${failed(run.static_rule)} of ${end - start}`],
      ["NeuralRoute's share before", percent(before)],
      ["In the 300 requests after", percent(after)],
    ]),
    p("", never
      ? `NeuralRoute never sent ${target} a request here, so the outage did not affect it. In this simulator the cheap model only wins on longer, easy requests.`
      : after < before / 2
        ? "The model works again, but its old errors still count against it. An avoided model gets no new calls that could improve its record."
        : "The model won back at least half of its usual traffic within 300 requests."));
}

function startOutage() {
  stream = readRequests(router, data.stream);
  streamPredictions = stream.map((t) => predictAll(router, t.request));
  fill($("outage-model"), router.models.map((m) => [m.id, m.id]), "local-balanced");
  fill($("max-age"), [["", "Never: published experiments"], [300, "5 minutes: the API's setting"], [60, "1 minute"]], "");
  const slow = results.recovery.slice(2).findIndex((share) => share > 0.02);
  $("outage-caption").textContent =
    `Computed live on ${stream.length.toLocaleString("en")} simulated requests. How long recovery takes depends on the trained router: in the published check, with a router trained on fewer requests, the model stayed below 2% of traffic for about ${(slow * 300).toLocaleString("en")} requests after the outage.`;
  $("outage-form").addEventListener("submit", (e) => e.preventDefault());
  $("outage-form").addEventListener("change", renderOutage);
  renderOutage();
}

// ---- Published results ---------------------------------------------------------------------

function startResults() {
  const { policies, easy_regret: easy, shift_regret: shift, degradation, outage_success: up } = results;
  const row = (name, pick, format) => [name, format(pick("static_rule")), format(pick("neuralroute"))];
  $("results-table").replaceChildren(table(["Experiment", "Fixed rules", "NeuralRoute"], [
    row("Quality", (x) => policies[x].mean_quality, score),
    row("Cost per 1,000 requests", (x) => policies[x].mean_cost_usd, perThousand),
    row("Regret, lower is better", (x) => policies[x].mean_regret, score),
    row("Regret on easy requests", (x) => easy[x], score),
    row("Regret on much harder traffic", (x) => shift.severe_shift[x], score),
    row("Quality while a model degrades", (x) => degradation[x].second_half.mean_quality, score),
    row("Successful during an outage", (x) => up[x], (v) => percent(v, 1)),
  ]));
  const { neuralroute: nr, static_rule: rules } = policies;
  const [difference, low, high] = results.regret_against_strong;
  const gains = results.regret_removed_by_seed;
  $("caveats").replaceChildren(...[
    `Always using the strongest model scores higher: ${score(results.always_strong.mean_quality)} against ${score(nr.mean_quality)}. NeuralRoute has ${score(Math.abs(difference))} less regret, but the interval runs from ${score(low)} to ${score(high)}, so a tie cannot be ruled out.`,
    `NeuralRoute removed ${percent(1 - nr.mean_regret / rules.mean_regret)} of the fixed rules' regret. Over ${gains.length} random seeds, that ranged from ${percent(Math.min(...gains))} to ${percent(Math.max(...gains))}.`,
    `Almost all of that gain comes from easy requests.`,
    `Switching to the strongest model when unsure raised regret in ${results.fallback_worse_in_seeds} of ${gains.length} seeds. Try "Trust the best score" above.`,
    `On much harder traffic, the advantage shrinks from ${score(shift.no_shift.static_rule - shift.no_shift.neuralroute)} to ${score(shift.severe_shift.static_rule - shift.severe_shift.neuralroute)}.`,
  ].map((content) => el("li", {}, content)));
}

const SUGGESTIONS = [
  ["Give the hard coding request half a cent", "route", () => chooseSample("budget")],
  ["Set limits that no model can meet", "route", () => chooseSample("impossible")],
  ["Make the strong model 85% cheaper", "tradeoff", () => chooseTradeoff(PRESETS.discount)],
  ["Take the strong model down", "outage", () => {
    $("outage-model").value = "local-strong";
    renderOutage();
  }],
];

function startSuggestions() {
  $("suggestions").replaceChildren(...SUGGESTIONS.map(([name, section, run]) => {
    const button = el("button", { type: "button", class: "link" }, name);
    button.addEventListener("click", () => {
      run();
      $(section).scrollIntoView();
    });
    return el("li", {}, button);
  }));
}

try {
  const [routerData, ...rest] = await Promise.all(["data/router.json", "data/requests.json", "data/results.json"].map(getJson));
  [data, results] = rest;
  router = loadRouter(routerData);
  startRoute();
  startTradeoff();
  startOutage();
  startResults();
  startSuggestions();
} catch (error) {
  console.error(error);
  $("guess").textContent = "";
  $("decision").replaceChildren(p("", "The router could not be loaded. Reload the page to try again, or read the "),
    el("a", { href: "https://github.com/Sudeepxe/neuralroute#results-and-benchmarks" }, "results on GitHub"));
}
