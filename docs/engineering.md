# Engineering

How the code, the published results and the dependencies are checked.
[Documentation index](README.md)

## What runs, and when

```mermaid
flowchart LR
    PR["Pull request<br/>or push to main"] --> CI["ci.yml<br/>lint, types, tests,<br/>published results, Docker"]
    PR --> SEC["security.yml<br/>CodeQL, package audit"]
    M["Every Monday"] --> SEC
    W["Every Wednesday"] --> B["benchmark.yml<br/>tests and results on the<br/>newest dependencies"]
    D["Demo change<br/>on main"] --> H["deploy-demo.yml<br/>upload, then test<br/>the public page"]
    R["On request"] --> C["benchmark.yml<br/>your seed and size"]
```

| Workflow | Job | What it proves |
|---|---|---|
| [`ci.yml`](../.github/workflows/ci.yml) | Lint, types and package | Ruff, mypy and Bandit pass, and the package builds |
| | Tests | The suite passes on Python 3.12 and 3.14 with at least 80% coverage |
| | Published results | All eight saved results can still be reproduced, and a repeated run is identical |
| | Docker image | The image starts, routes within a budget, runs a model, and isn't root |
| | Demo | The page shows the committed results, its router makes the Python decisions, and it works in a browser |
| [`security.yml`](../.github/workflows/security.yml) | CodeQL | Scans the Python code, the demo's JavaScript and the workflow files |
| | Known vulnerabilities | No public advisory affects a package in `uv.lock` |
| [`benchmark.yml`](../.github/workflows/benchmark.yml) | Newest dependencies | A new release of a dependency has not broken the code or moved a result |
| | Benchmark with chosen settings | Runs the benchmark from the Actions tab and keeps the result as a download |
| [`deploy-demo.yml`](../.github/workflows/deploy-demo.yml) | Upload, then test | The public demo serves the files on `main` and works without an account |

Pull requests install exactly what `uv.lock` pins. GitHub switches off scheduled workflows
after 60 days without a commit, and they can be switched back on in the Actions tab.

## Reproducing the published results

```bash
neuralroute experiment verify
```

This repeats all seven experiments, plus the main benchmark saved by `neuralroute benchmark`,
and compares every value with `evidence/`. It changes no file.

- **Tolerance:** a rate, score, dollar amount or second may differ by 0.01. Counts and totals
  above 1 may differ by 1%. Text and the set of values must match exactly.
- **Why not zero:** the results were made on macOS. On Linux, tiny floating-point differences
  change a few predictions. The largest difference seen is 0.0063, from two requests out of
  315. Repeated runs on one machine are identical.
- **What it can't show:** that the simulator resembles real models.

The locked scikit-learn, NumPy, pandas and SciPy are the versions that made the published
results. The newest releases available on 2026-12-28 reproduced them too.

### When a change moves a result

If that's intended, run the experiment again with `neuralroute experiment run`, commit the new
evidence, and update every document and chart that quotes the old number. The demo repeats the
routing code in JavaScript, so run `python demo/build_data.py` and its
[tests](../demo/README.md#check-it) as well.

## Behaviour in the API and in the experiments

Two fixes change how live traffic is handled. The experiments keep the old values so that their
published results stay valid.

| Setting | API | Published experiments |
|---|---:|---:|
| First circuit breaker wait | 5 s | 10 s |
| Errors expire after | 300 s | Never |

Before the fix, the circuit breaker doubled its wait before using it, so a configured 5
seconds became 10. The experiments now ask for 10 seconds and give identical results.

### Recovery after an outage

The router avoids models with recent errors. An avoided model gets no calls, so its errors
used to stay recent forever. [This check](research/recovery_with_expiry.py) takes one
model down for 270 requests, one second apart, and repeats it with five seeds:

| Errors expire after | Traffic share, requests 301 to 600 after the outage | Failed requests during it | Mean regret after it |
|---|---:|---:|---:|
| Never | 0% to 1% | 6 to 10 | 0.046 to 0.056 |
| 900 s | 0% to 1% | 6 to 10 | 0.043 to 0.052 |
| **300 s** | **13% to 28%** | **6 to 10** | **0.042 to 0.051** |
| 60 s | 18% to 29% | 11 to 15 | 0.041 to 0.051 |

Before the outage, the model had 24% to 36% of traffic. A limit of 60 seconds returns a
little sooner, but keeps trying the model while it's down. Mean quality after the outage is lower
with a limit than without, by 0.023 to 0.033 at 300 seconds, because the router stops
overusing the strongest model. Cost falls too.

### Prediction speed

Each decision asks 600 trees for a prediction. Calling scikit-learn's public method on
every tree spent nearly all its time checking the input, so the router now reads the
fitted trees directly. A test requires exactly the same numbers. On one Linux machine,
the load test went from 11 to 13 decisions per second to between 219 and 263. The committed
load test is from v1.0.0 on a different machine and wasn't replaced.

## Test layers

| Folder | What it covers |
|---|---|
| `tests/unit` | Utility, limits, circuit breaker, retries, deadlines, configuration, predictions and result comparison |
| `tests/property` | Limits hold for generated requests |
| `tests/integration` | Dataset to statistics, without leakage |
| `tests/api` | Every endpoint, validation and error reporting |
| `tests/cli` | Commands, including that a wrong published number is caught |

## Security

- **Packages:** `uv.lock` pins every version and hash. `pip-audit` checks them all.
- **Code:** CodeQL and Bandit.
- **Workflows:** actions are pinned to full commit hashes. Tokens are read-only, apart
  from uploading CodeQL findings.
- **Secrets:** there is one, `HF_TOKEN`. Only `deploy-demo.yml` reads it, only on `main`, and
  only in the step that uploads the demo.
- **Image:** runs as a non-root user with the locked packages. Compose publishes the port on
  your own machine only, because the API has no authentication.
- **Updates:** Dependabot proposes one grouped update a month, after a seven-day wait.

The [threat model](security/threat-model.md) lists what remains open.

## Updating a package

```bash
uv lock --upgrade-package NAME
uv sync --extra dev
pytest && neuralroute experiment verify
```
