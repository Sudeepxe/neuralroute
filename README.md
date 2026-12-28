<div align="center">

<img src="docs/assets/readme/logo.svg" alt="NeuralRoute logo: one request branching to three models, with one route chosen" width="112">

# NeuralRoute

**Which model should answer this request?**

A router that predicts how well each candidate model would handle a request,<br />
weighs that against cost, latency and failure risk,<br />
and explains the choice it makes.

[![CI](https://img.shields.io/github/actions/workflow/status/Sudeepxe/neuralroute/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Sudeepxe/neuralroute/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f4c430?style=flat-square)](LICENSE)
[![Evaluated on a simulator](https://img.shields.io/badge/evaluated_on-simulator-7c4ddb?style=flat-square)](#limitations)

[Quick start](#quick-start) · [Architecture](#system-architecture) · [Results](#results-and-benchmarks) · [Limitations](#limitations) · [Documentation](docs/README.md)

[<img src="docs/assets/readme/live-demo.svg" alt="Live Demo: try NeuralRoute in your browser" height="44">](https://sudeepxe12-neuralroute.static.hf.space)<br />
<sub>The trained router runs live in your browser. The three models it chooses between are simulated.</sub>

<img src="docs/assets/readme/hero.png" alt="Three requests with the router's predicted utility for each model. Hard code goes to the strong model, an easy question to the balanced model, and a long summary to the cheap model. Mean quality is 0.776 against 0.661 for fixed rules, with 43 percent less regret, at 25 percent lower cost than always using the strongest model, which scores 0.805." width="1000">

<br />

<sub>Status: v1.0.0. All results come from a simulator with three invented models. No real language model has been routed or evaluated.</sub>

</div>

## Overview

Sending every request to the strongest model is slow and expensive. Sending
everything to the cheapest one gives poor answers. Fixed rules such as "hard questions
go to the big model" sit in between, but they don't react when prices change or a
model starts to fail.

NeuralRoute treats the choice as a prediction problem. It learns the expected quality
of each model from features of the request, then picks the model with the best utility:

```text
utility = quality − 2.0 × cost ($) − 0.15 × latency (s) − 1.5 × failure probability
```

What the experiments show:

- **It beats fixed rules, at a price.** Mean quality rises from 0.661 to 0.776, and
  regret falls by 43%. Mean cost is 1.9 times higher.
- **Always using the strongest model scores higher still.** That simple policy reaches
  0.805. NeuralRoute gives up 0.029 of quality to cost 25% less.
- **It moves away from a failing model.** As one model degraded, its quality slipped from
  0.77 to 0.74, while fixed rules fell from 0.57 to 0.42.
- **It is slow to trust a recovered model.** After an outage it avoided the healthy model
  for more than 2,000 requests. The API now forgets errors after five minutes, which
  [shortens this](docs/engineering.md#recovery-after-an-outage).
- **The confidence fallback doesn't pay for itself.** Turning it off lowered regret.

Regret is the utility lost against an oracle that sees every outcome in advance.

## Key features

| Implemented | How it works |
|---|---|
| Learned quality prediction | One random forest per model, trained on 14 request features |
| Utility-based choice | A linear formula with adjustable weights for cost, latency and failure risk |
| Hard limits | Maximum cost, maximum latency, minimum quality, and allowed or blocked models |
| Confidence fallback | Uses the strongest eligible model when the trees disagree too much |
| Live health tracking | Recent errors lower a model's score, and a circuit breaker removes it after 5 failures in a row |
| Safe execution | Timeouts, retries with exponential backoff, and an optional deadline for the whole call |
| Explained decisions | Every decision records each model's predicted quality, cost, latency, utility and reason for exclusion |
| Experiments | Benchmark, ablations, data size, distribution shift, degradation, outage and price change |
| CLI and HTTP API | A Typer command line and a FastAPI service with Prometheus metrics |

**Not implemented:** adapters for real model providers, learning from live traffic,
persistent storage, authentication, rate limiting and OpenTelemetry tracing. The
tracing libraries are installed, but no code uses them.

## System architecture

```mermaid
flowchart TD
    Q["Request<br/>task, difficulty, length, limits"] --> F["Extract 14 features"]
    F --> P["Predict quality per model<br/>3 random forests"]
    P --> U["Score utility<br/>quality, cost, latency, failure risk"]
    H["Health registry<br/>recent errors, circuit state"] --> U
    U --> L["Drop ineligible models<br/>limits, open circuits"]
    L --> C{"Trees agree on<br/>the best model?"}
    C -->|"yes"| B["Best utility"]
    C -->|"no"| S["Strongest eligible model"]
    B --> E["Model client<br/>timeout, retry, circuit breaker"]
    S --> E
    E --> M["Simulated model"]
    M -->|"success or failure"| H
```

`POST /route` stops once a model is chosen. `POST /infer` continues to the simulated
model and updates its health. If no model meets the limits, the router returns no
selection instead of breaking one.

The [architecture overview](docs/architecture/overview.md) describes each package, and nine
[decision records](docs/README.md#design-decisions) explain the main trade-offs.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.12+ |
| Machine learning | scikit-learn, NumPy, pandas, SciPy |
| Interfaces | FastAPI and Uvicorn for HTTP, Typer and Rich for the CLI |
| Data contracts | Pydantic 2, pydantic-settings |
| Observability | structlog, Prometheus client |
| Quality | pytest, Hypothesis, Ruff, mypy, Bandit, CodeQL, pip-audit, GitHub Actions |
| Packaging | uv lockfile, Hatchling, Docker, Docker Compose |

## Installation

You need Python 3.12 or newer and Git. No GPU, API key or dataset download is needed.

```bash
git clone https://github.com/Sudeepxe/neuralroute.git
cd neuralroute
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
neuralroute init
neuralroute doctor
```

`neuralroute doctor` should end with `OK`. To install the exact versions CI uses, run
`uv sync --extra dev` with [uv](https://docs.astral.sh/uv/) instead of the last
`pip` command.

## Quick start

Train the router. This simulates 4,000 requests and saves the model in
`experiments/models/latest`:

```bash
neuralroute train
```

Route a hard coding request:

```bash
neuralroute route --task-type code --difficulty 0.8
```

The output lists every candidate, shortened here:

```text
request=cli-request policy=neuralroute selected=local-strong confidence=0.914
  - local-cheap: eligible quality=0.060 cost=0.000138 latency=0.2264 utility=0.004
  - local-balanced: eligible quality=0.473 cost=0.0023 latency=0.578 utility=0.367
  - local-strong: eligible quality=0.755 cost=0.0138 latency=1.432 utility=0.503
```

Start the API:

```bash
uvicorn neuralroute.api.app:app
```

In a second terminal, send the same request with a budget of half a cent:

```bash
curl -s -X POST localhost:8000/route -H 'Content-Type: application/json' \
  -d '{"task_type": "code", "difficulty": 0.8, "max_cost_usd": 0.005}'
```

The strong model is now excluded with `exceeds_max_cost`, and the router picks
`local-balanced`. The [command and API reference](docs/reference.md) covers the rest.

To run the main benchmark:

```bash
neuralroute benchmark --seed 42
```

This replaces `evidence/benchmarks/main_benchmark_latest.json`. Run
`git restore evidence` to get the committed version back. To check the published results
without changing any file, run `neuralroute experiment verify`.

## Visual showcase

### NeuralRoute sits between fixed rules and the strongest model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/benchmark-dark.png">
  <img src="docs/assets/readme/benchmark-light.png" alt="Left: quality against cost. Fixed rules score 0.66 at 5.5 dollars per thousand requests, NeuralRoute 0.78 at 10.7 and always using the strongest model 0.81 at 14.2. Right: mean regret is 0.044 for NeuralRoute, 0.057 for always strongest, 0.078 for fixed rules, 0.171 for random and 0.351 for cheapest." width="900">
</picture>

The oracle scores slightly lower on quality than NeuralRoute because it maximizes utility
and accepts a cheaper model when the quality difference is small. The strongest-model
policy was added in a [supplementary check](docs/research/supplementary_checks.py), because
the original benchmark left it out.

### The router learned where the strong model is worth paying for

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/decision-map-dark.png">
  <img src="docs/assets/readme/decision-map-light.png" alt="Model chosen for seven task types across difficulty from 0 to 1. Code, math and reasoning always go to the strong model. Question answering, creative, structured output and summarization go to the balanced model when easy and to the strong model when harder." width="900">
</picture>

Each cell is one decision for a 200-token request. Code, math and reasoning always go to
the strong model. Other tasks start on the balanced one. The isolated cells are prediction
noise, and the cheap model only wins on longer, easy requests like the one in the hero image.

### It avoids failing models, then avoids them for too long

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/failure-response-dark.png">
  <img src="docs/assets/readme/failure-response-light.png" alt="Left: as one model degrades, NeuralRoute's quality goes from 0.77 to 0.74 and fixed rules from 0.57 to 0.42. Right: both policies leave a model during an outage. Fixed rules return immediately, while NeuralRoute sends it about 1 percent of traffic or less until roughly request 3,000." width="900">
</picture>

A model's error history only changes when it receives traffic. Once NeuralRoute stops
sending requests, the old failures stay in the window and keep the score low. Fixed rules
ignore health scores, so they return as soon as the circuit closes. These charts show the
published experiment, which has no age limit on errors.

### The advantage shrinks under drift, and more data doesn't help

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/limits-dark.png">
  <img src="docs/assets/readme/limits-light.png" alt="Left: the regret gap between fixed rules and NeuralRoute narrows from 0.058 with no shift to 0.006 with severe shift. Right: NeuralRoute's quality is 0.785 with 280 training requests and 0.776 with 2,800." width="900">
</picture>

The severe workload is mostly hard code and math, where fixed rules also choose the strong
model. The flat curve suggests the simulated task is simple enough to learn from a few
hundred requests.

### Every endpoint is documented in the running service

<img src="docs/assets/readme/api-docs.png" alt="Interactive API documentation listing the health, ready, route, infer, routing lookup, models and metrics endpoints" width="900">

The API serves this page at `/docs`.

## Project structure

```text
neuralroute/
├── src/neuralroute/
│   ├── simulation/      # model profiles, request generator, outcome formulas
│   ├── features/        # the 14 request features
│   ├── models/          # random forests and the confidence signal
│   ├── training/        # dataset, leakage-free split, training
│   ├── routing/         # utility, limits, baselines and the learned policy
│   ├── inference/       # model client, retries, health and circuit breaker
│   ├── providers/       # provider interface and the simulated provider
│   ├── evaluation/      # paired evaluation, metrics and statistics
│   ├── experiments/     # experiment runner and seven scenarios
│   ├── api/             # FastAPI service
│   ├── cli/             # the `neuralroute` command
│   ├── observability/   # JSON logs and Prometheus metrics
│   └── security/        # request bounds and redaction helpers
├── configs/main.yaml    # benchmark settings
├── demo/                # browser demo, its tests and build script
├── evidence/            # committed experiment results
├── scripts/             # load test, reproducibility and Docker checks
├── tests/               # unit, property, integration, API and CLI tests
└── docs/                # architecture, research, decisions, operations, security
```

## Technical implementation

### Simulated data

Three model profiles stand in for real ones. Each has a base quality per task, a
sensitivity to difficulty, and formulas for latency, cost and failure. Averages over the
default 500-request sample from `neuralroute dataset inspect`:

| Model | Mean quality | Mean cost per 1,000 requests |
|---|---:|---:|
| `local-cheap` | 0.321 | $0.15 |
| `local-balanced` | 0.621 | $2.40 |
| `local-strong` | 0.806 | $14.39 |

The benchmark generates 4,000 requests across seven task types and runs each against all
three models. All three rows for a request stay in the same split: 70% training, 15%
validation and 15% test. The validation split is not used for tuning.

### Quality model

Each candidate has a `RandomForestRegressor` with 200 trees and a depth limit of 8.
Features cover length, difficulty, ambiguity, instruction count, output needs and task type.
Cost and latency are calculated from the model's profile, so a price change affects routing
without retraining.

### Confidence

Confidence falls as the trees disagree: `1 − standard deviation / 0.18`, limited to the
range 0 to 1. Below 0.4, the router uses the strongest eligible model. Both constants were
set by hand and never calibrated.

### Evaluation method

Every policy sees the same test requests and the same recorded outcomes, so comparisons
are paired. Intervals come from 2,000 bootstrap resamples and p-values from a Wilcoxon
signed-rank test. Failed requests score zero quality.

```mermaid
flowchart LR
    G["Generate requests<br/>seeded"] --> R["Run all 3 models<br/>on every request"]
    R --> S["Split by request"]
    S -->|"70%"| T["Train forests"]
    S -->|"15%"| V["Evaluate every policy"]
    T --> V
    V --> O["Compare with oracle<br/>regret, intervals"]
    O --> J["JSON in evidence/"]
```

## Results and benchmarks

### Main benchmark

601 test requests, seed 42, from
[`benchmark_latest.json`](evidence/benchmarks/benchmark_latest.json):

| Policy | Quality | Cost per 1,000 | p95 latency | Mean regret |
|---|---:|---:|---:|---:|
| Cheapest, also the fastest | 0.309 | $0.14 | 0.35 s | 0.351 |
| Random | 0.569 | $5.55 | 1.91 s | 0.171 |
| Fixed rules | 0.661 | $5.51 | 1.88 s | 0.078 |
| **NeuralRoute** | **0.776** | **$10.72** | **1.94 s** | **0.044** |
| Oracle, sees outcomes in advance | 0.772 | $8.87 | 1.90 s | 0.000 |

- Against fixed rules, quality improves by 0.115 (95% interval 0.102 to 0.128) and regret
  falls by 0.034 (0.011 to 0.056).
- **The regret gain comes from easy requests.** There it falls from 0.144 to 0.023.
  On medium and hard requests the two policies are nearly level.

### Checks the original benchmark left out

The same test split, from
[`supplementary_checks.json`](docs/research/supplementary_checks.json):

| Policy | Quality | Cost per 1,000 | Mean regret |
|---|---:|---:|---:|
| Always the strongest model | 0.805 | $14.24 | 0.057 |
| NeuralRoute | 0.776 | $10.71 | 0.044 |
| NeuralRoute without the confidence fallback | 0.775 | $10.35 | 0.038 |
| Best choice using the simulator's own formulas | 0.776 | $9.90 | 0.023 |

- **Against the strongest model**, the regret difference is −0.013, with an interval of
  −0.031 to 0.005. This seed alone can't rule out a tie. NeuralRoute had lower regret in 9
  of 10 seeds.
- **The confidence fallback** raised regret by 0.006 (0.001 to 0.014), and it was worse
  in 8 of 10 seeds.
- **Zero regret isn't achievable.** Even a policy that knows the simulator's formulas
  scores 0.023, because random noise and failures can't be predicted.
- Across the 10 seeds, NeuralRoute removed between 35% and 76% of the fixed rules' regret.

### Other experiments

| Experiment | Result |
|---|---|
| [Feature ablations](docs/research/report.md#15-which-features-matter) | Removing any feature group changes quality by about 0.004 at most |
| [Training data size](docs/research/report.md#14-how-sensitive-is-it-to-training-data-size) | No benefit from 280 to 2,800 requests |
| [Distribution shift](docs/research/report.md#12-how-robust-is-it-to-distribution-shift) | The regret advantage narrows from 0.058 to 0.006 |
| [Degradation](docs/research/report.md#13-what-happens-during-model-degradation) | Traffic to the failing model drops from 14.8% to 9.8% |
| [Outage](docs/research/report.md#16-what-happens-during-outages) | Success stays at 97.8% during the outage, against 95.2% for fixed rules |
| [Price change](docs/research/report.md#2-why-is-static-routing-insufficient) | An 85% discount moves the strong model from 73% to 85% of traffic |
| [Load test](evidence/load_tests/load_test_latest.json) | About 66 to 69 routing decisions per second in one process, without a network. Measured on v1.0.0, before [predictions became faster](docs/engineering.md#prediction-speed) |

## Configuration

Routing settings are Python defaults in
[`routing_config.py`](src/neuralroute/config/routing_config.py):

| Setting | Default | Change it through |
|---|---|---|
| Cost, latency and failure weights | 2.0, 0.15, 1.5 | Python |
| Confidence threshold | 0.4 | Python |
| Maximum cost, maximum latency, minimum quality | None | Python or each API request |
| Allowed and blocked models | None | Python |

Benchmark settings come from a YAML file.
[`configs/main.yaml`](configs/main.yaml) holds the published ones:

```bash
neuralroute benchmark --config configs/main.yaml --seed 7
```

The API reads three environment variables, from the shell or a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `NEURALROUTE_LOG_LEVEL` | `INFO` | Log detail |
| `NEURALROUTE_RANDOM_SEED` | `42` | Simulator seed, and training seed when no saved model exists |
| `NEURALROUTE_HEALTH_MAX_AGE_SECONDS` | `300` | Age at which a model's past calls stop counting towards its error rate |

The provider keys, database URL and Redis URL in `.env.example` are placeholders that
nothing reads yet. No credentials are needed.

## Testing

```bash
pytest
ruff check .
mypy src/neuralroute
bandit -r src/neuralroute -c pyproject.toml -ll
neuralroute experiment verify
```

Checked on 2026-12-28 on Linux with Python 3.12:

- All 101 tests, Ruff, mypy and Bandit passed. Coverage was 85%, counting branches.
- `experiment verify` repeated all seven experiments. Degradation and price change matched
  the committed results exactly. The others differed by at most 0.007 in any rate or score,
  probably because the platform differs.

Every pull request repeats these checks, and also tests the Docker image and scans for
vulnerabilities. [Engineering](docs/engineering.md) explains the workflows, the tolerance
and what is not covered.

### Known repository issues

- **The committed results don't record a Git commit.** They were made before the repository
  had one. New runs record it, and whether the code had uncommitted changes.
- **Some settings are placeholders.** `DATABASE_URL`, `REDIS_URL` and the OpenTelemetry
  packages are declared, but no code uses them.
- **The confidence fallback still raises regret.** Removing it would change the
  published results, so it stays until it can be calibrated.

## Roadmap

**Completed**

- Simulator, learned router, baselines and paired evaluation
- Seven experiments with committed results
- CLI, HTTP API, metrics, Docker image and v1.0.0 release
- Faster return to a recovered model in the API
- Locked dependencies, security scans and automatic checks of the published results

**In progress**

- Nothing is recorded as in progress.

**Not started**

- Connect a real model provider and measure real answer quality
- Calibrate the confidence score, or remove the fallback
- Learn from live outcomes
- Add tracing with OpenTelemetry

## Limitations

- **Everything is simulated.** The models, prices, latencies and quality scores are invented.
  The results show how the method behaves and say nothing about real models or savings.
- **The router is told the difficulty.** Requests arrive with difficulty and ambiguity
  already scored. A real system would have to estimate them from text, and there is no code
  for that.
- **Training and testing share one simulator.** Real traffic would be messier and harder
  to predict.
- **The baselines are simple.** The fixed-rule policy is hand-written and was not tuned.
- **Confidence is not a probability.** It has never been compared with actual accuracy.
- **Recovery takes time.** The API can ignore a healthy model for up to about five minutes
  after an outage. In the published experiments there is no such limit.
- **State lives in memory.** Restarting the API clears health history and past decisions.
- **The API has no authentication or rate limiting.** Run it only on a trusted network.

## Documentation

| Topic | Document |
|---|---|
| Index of all documents | [docs/README.md](docs/README.md) |
| Commands, endpoints and settings | [Reference](docs/reference.md) |
| Packages and request flow | [Architecture overview](docs/architecture/overview.md) |
| Full results and method | [Research report](docs/research/report.md) |
| CI, reproduction and recent fixes | [Engineering](docs/engineering.md) |
| Running the service | [Operations runbook](docs/operations/runbook.md) |
| Security | [Threat model](docs/security/threat-model.md) |
| Release history | [Changelog](CHANGELOG.md) |

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, checks and
the rule that every published number must come from a real run.

## License

Released under the [MIT License](LICENSE).
