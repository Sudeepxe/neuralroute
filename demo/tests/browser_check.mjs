// Opens the demo the way a visitor would: fresh browser, no account, no cookies.
//
//   node demo/tests/browser_check.mjs http://127.0.0.1:8000/
//
// Set BROWSER_CHANNEL=chrome to use an installed Chrome. Set CHECK_DEPLOYED=1 to
// also require that the site serves exactly the files in demo/site.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const url = process.argv[2];
const site = new URL("../site/", import.meta.url);
const deployed = process.env.CHECK_DEPLOYED === "1";

if (deployed) {
  // index.html and README.md are left out: the host may add its own tags.
  const files = ["app.js", "charts.js", "engine.js", "guess.js", "style.css", "data/router.json", "data/requests.json", "data/results.json"];
  const current = async () => {
    for (const file of files) {
      const response = await fetch(new URL(file, url), { cache: "no-store" });
      if (!response.ok) return `${file}: HTTP ${response.status}`;
      if (!Buffer.from(await response.arrayBuffer()).equals(readFileSync(new URL(file, site)))) return `${file} is old`;
    }
    return null;
  };
  let problem;
  for (let attempt = 0; attempt < 20 && (problem = await current()); attempt++) {
    console.log(`Waiting for the new version (${problem})`);
    await new Promise((done) => setTimeout(done, 15000));
  }
  assert.equal(problem, null);
  console.log("ok  every file matches the repository");
}

const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || undefined });
const check = async (name, options, body) => {
  const context = await browser.newContext(options);
  const page = await context.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  const origins = new Set();
  page.on("request", (r) => r.url().startsWith("http") && origins.add(new URL(r.url()).origin));
  try {
    await body(page, { problems, origins });
  } catch (error) {
    console.error(`FAILED  ${name}\nBrowser messages: ${problems.join("\n") || "none"}`);
    throw error;
  }
  await context.close();
  console.log(`ok  ${name}`);
};
const open = async (page) => {
  const response = await page.goto(url);
  assert.equal(response.status(), 200);
  await page.locator("#suggestions button").first().waitFor({ timeout: 30000 }); // drawn last
};
const text = (page, id) => page.locator(`#${id}`).innerText();
const pick = (page) => page.locator("#decision .pick").innerText();

try {
  await check("every example gets the expected decision, and nothing fails to load", {}, async (page, { problems, origins }) => {
    await open(page);
    assert.equal(await pick(page), "local-strong"); // the first thing a visitor sees
    const expected = {
      code: ["local-strong", /outweighs the extra cost/],
      easy: ["local-balanced", /not by enough to justify/],
      summary: ["local-cheap", /longer than any in training/],
      budget: ["local-balanced", /local-strong \(costs \$0\.0138, above your limit of \$0\.005\)/],
      unsure: ["local-strong", /trees disagree about local-balanced/],
      impossible: ["None", /picks nothing instead of ignoring one/],
    };
    const samples = await page.locator("#sample option").evaluateAll((all) => all.map((o) => o.value).filter(Boolean));
    assert.deepEqual(samples, Object.keys(expected));
    for (const [id, [model, reason]] of Object.entries(expected)) {
      await page.locator("#sample").selectOption(id);
      assert.equal(await pick(page), model, id);
      assert.match(await text(page, "decision"), reason);
    }
    assert.deepEqual(problems, []);
    if (!deployed) assert.deepEqual([...origins], [new URL(url).origin]);
  });

  await check("a visitor's own request works, and difficulty changes the choice", {}, async (page) => {
    await open(page);
    await page.locator("#prompt").fill("What does this error message mean?");
    assert.match(await text(page, "guess"), /question, about 9 tokens/);
    await page.locator("#difficulty").fill("0.05");
    assert.equal(await pick(page), "local-balanced");
    await page.locator("#difficulty").fill("0.9");
    assert.equal(await pick(page), "local-strong");
    await page.locator("#prompt").fill("Write a poem about rain");
    assert.equal(await page.locator("#task").inputValue(), "creative");
  });

  await check("bad input is explained, capped and shown only as text", {}, async (page) => {
    await open(page);
    await page.locator("#route-form details summary").click();
    for (const id of ["length", "output", "instructions"]) {
      const good = await page.locator(`#${id}`).inputValue();
      for (const bad of ["", "0", "-5", "1.5", "999999999"]) {
        await page.locator(`#${id}`).fill(bad);
        assert.match(await text(page, "decision"), /must be a whole number from 1 to/, `${id}=${bad}`);
      }
      await page.locator(`#${id}`).fill(good);
      assert.equal(await pick(page), "local-strong");
    }
    await page.locator("#prompt").fill("   ");
    assert.match(await text(page, "guess"), /Write a request/);
    await page.locator("#prompt").fill("<img src=x onerror=document.title='hacked'><script>document.title='hacked'</script>");
    assert.equal(await page.locator("main img, main script").count(), 0);
    assert.notEqual(await page.title(), "hacked");
    await page.locator("#prompt").fill("");
    await page.locator("#prompt").focus();
    await page.keyboard.insertText("summary ".repeat(1000));
    assert.equal((await page.locator("#prompt").inputValue()).length, 2000);
  });

  await check("a cell of the decision map loads that request", {}, async (page) => {
    await open(page);
    assert.equal(await page.locator("#map-chart .cell").count(), 7 * 21);
    await page.locator("#map-chart .cell").first().click();
    assert.equal(await page.locator("#task").inputValue(), "qa");
    assert.equal(await page.locator("#difficulty").inputValue(), "0");
  });

  await check("the benchmark gives the published numbers and reacts to settings", {}, async (page) => {
    await open(page);
    const summary = () => text(page, "tradeoff-text");
    const published = await summary();
    assert.match(published, /scores 0\.776 and costs \$10\.71[^]*0\.029 worse than always using the strongest model, at 25% lower cost/);
    for (const name of ["Cut costs", "Answer fast", "Strong model 85% off"]) {
      const before = await summary();
      await page.locator("#preset").getByText(name).click();
      assert.notEqual(await summary(), before, name);
      assert.equal(await page.locator("#cost-chart .hollow").count(), 1);
    }
    await page.locator("#preset").getByText("Published settings").click();
    assert.equal(await summary(), published);
    await page.locator("#fallback").selectOption("score");
    assert.match(await text(page, "tradeoff-table"), /0\.038/);
  });

  await check("any model can be taken down", {}, async (page) => {
    await open(page);
    for (const model of ["local-cheap", "local-balanced", "local-strong"]) {
      await page.locator("#outage-model").selectOption(model);
      assert.match(await text(page, "outage-chart-title"), new RegExp(model));
      for (const age of ["", "300", "60"]) {
        await page.locator("#max-age").selectOption(age);
        assert.match(await text(page, "outage-result"), /\d+ of 270/);
      }
    }
    assert.match(await text(page, "outage-result"), /\d+ of 270[^]*\d+ of 270/);
  });

  await check("suggestions, tables and keyboard use work", {}, async (page) => {
    await open(page);
    for (const button of await page.locator("#suggestions button").all()) await button.click();
    assert.equal(await pick(page), "None");
    assert.equal(await page.locator("#strong-price").inputValue(), "0.15");
    assert.equal(await page.locator("#outage-model").inputValue(), "local-strong");
    for (const id of ["cost-chart", "latency-chart", "outage-chart", "map-chart"]) assert.ok(await page.locator(`#${id} svg`).count(), id);
    for (const id of ["map-table", "tradeoff-table", "outage-table", "results-table"]) assert.ok(await page.locator(`#${id} td`).count(), id);
    await page.locator("#cost-chart .hit").first().focus();
    assert.ok(await page.locator("#tooltip").isVisible());
  });

  await check("the page says that the models are simulated", {}, async (page) => {
    await open(page);
    assert.match(await page.locator("header").innerText(), /models it chooses between are simulated/);
  });

  await check("it fits a phone screen", { viewport: { width: 375, height: 700 }, isMobile: true, hasTouch: true }, async (page) => {
    await open(page);
    assert.ok((await page.evaluate(() => document.documentElement.scrollWidth)) <= 375);
  });

  await check("missing data gives an explanation", {}, async (page) => {
    await page.route("**/router.json", (r) => r.abort());
    await page.goto(url);
    await page.getByText("The router could not be loaded").waitFor();
  });

  await check("links to GitHub work", {}, async (page) => {
    await page.goto(url);
    const links = await page.locator("a[href^='https://github.com']").evaluateAll((all) => all.map((a) => a.href));
    assert.ok(links.length >= 4);
    if (!deployed) return;
    for (const link of new Set(links)) assert.ok((await fetch(link)).ok, link);
  });
} finally {
  await browser.close();
}
