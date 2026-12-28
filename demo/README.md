# NeuralRoute demo

A static page where a visitor describes a request, sees which model the trained router
picks and why, changes prices and priorities, and takes a model down. No server, account
or API key. [Open the demo](https://sudeepxe12-neuralroute.static.hf.space) · [Back to the project README](../README.md)

## What is real

| Part of the page | Source |
|---|---|
| Decisions and the decision map | Computed live by the trained router, 600 decision trees |
| Cost and quality | Five policies replayed live on the 601 test requests of the main benchmark |
| Outage | 3,900 requests run live, with the health tracking and circuit breaker of the published experiment |
| Published results | Copied from `evidence/` and `docs/research/` by `build_data.py` |
| The three models | **Simulated.** Quality, prices, latency and failures come from hand-written formulas |
| Task and length guessed from text | Word rules in `site/guess.js`, for this demo only |

**No language model is called.** NeuralRoute has no code that reads a prompt, so the visitor
sets the difficulty.

## How it works

```mermaid
flowchart LR
    T["Train the router<br/>4,000 requests, seed 42"] --> B["build_data.py"]
    E["evidence/<br/>docs/research/"] --> B
    B --> J["site/data/<br/>trees, requests, results"]
    B --> P["tests/parity.json<br/>Python's decisions"]
    J --> S["Static page<br/>engine.js"]
    P -->|"engine.test.mjs"| S
    S -->|"deploy-demo.yml"| H["Hugging Face<br/>static Space"]
```

`site/engine.js` repeats the features, tree predictions, utility, limits, confidence
fallback, fixed rules, health tracking and circuit breaker in JavaScript. Tests compare it
with Python on 120 requests with limits, five benchmark settings and five outages. Every
decision must be identical, and scores must agree to six decimals.

The outage uses the main benchmark's router. The published outage check trained one on
fewer requests, and that one took longer to return to the recovered model.

Left out of the browser version: blocked and allowed model lists, the random and fastest
policies, retries, and executing a request.

## Run it locally

```bash
python3 -m http.server 8000 --directory demo/site
```

Then open <http://localhost:8000>. Opening `index.html` as a file does not work,
because browsers block module and data loading from `file://`.

## Check it

```bash
python demo/build_data.py --check          # data and Python decisions are current
node --test demo/tests/engine.test.mjs     # JavaScript makes the Python decisions
node demo/tests/browser_check.mjs http://localhost:8000/    # needs Playwright
```

CI runs all three on every pull request. `--check` retrains the router. Another computer can
grow slightly different trees, so it compares what they lead to, with the same tolerance
as `neuralroute experiment verify`.

## Change it

- **The routing code, simulator or results changed:** run `python demo/build_data.py`, then the
  tests. If they fail, `engine.js` needs the same change.
- **Deploy:** merge to `main`. `deploy-demo.yml` uploads `demo/site` and tests the public page.
  It needs a repository secret named `HF_TOKEN`.

## Hosting

The page runs on a Hugging Face static Space. These are free for every account, use no
compute and do not sleep. Creating Docker and CPU Gradio Spaces requires a paid plan
([documentation](https://huggingface.co/docs/hub/spaces-overview), checked 2026-12-28).
The project's HTTP API is not hosted: it has no authentication or rate limiting.

## Privacy and safety

- What a visitor types is never sent anywhere. The page's content security policy allows
  requests to its own address only.
- A request is limited to 2,000 characters and always shown as plain text. Numbers are held to
  the API's upper limits.
- The trees are stored as plain numbers. Loading them cannot run code.
