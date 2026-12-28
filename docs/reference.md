# Command and API reference

[Documentation index](README.md)

## Commands

Run any command with `--help` to see its options. Run them from the repository root, because
paths are relative.

| Command | Purpose | Main options (defaults) |
|---|---|---|
| `neuralroute init` | Create the `datasets`, `evidence` and `experiments` directories | |
| `neuralroute doctor` | Check installed packages and directories | |
| `neuralroute health` | Train and evaluate on 60 requests as a smoke test | |
| `neuralroute train` | Train and save the router | `--n-requests` (4000), `--seed` (42), `--output-dir` |
| `neuralroute evaluate` | Score a saved model on the test split | `--model-dir`, `--n-requests` (4000), `--seed` (42) |
| `neuralroute route` | Explain one decision | `--task-type` (qa), `--difficulty` (0.5), `--length-tokens` (200) |
| `neuralroute benchmark` | Compare all policies and save the result | `--seed` (42), `--n-requests` (4000) |
| `neuralroute dataset validate` | Check that no request appears in two splits | `--n-requests` (2000), `--seed` (42) |
| `neuralroute dataset inspect` | Show averages per model | `--n-requests` (500), `--seed` (42) |
| `neuralroute experiment run` | Run one scenario | `--scenario`, `--seed` (42) |
| `neuralroute experiment list` | List saved results | |
| `neuralroute experiment inspect CATEGORY NAME` | Print a saved result | |
| `neuralroute experiment compare CATEGORY NAMES...` | Show runtimes side by side | |
| `neuralroute experiment reproduce CATEGORY NAME` | Repeat a scenario with its saved seed | |
| `neuralroute model inspect` | Print a saved model's metadata | `--model-dir` |
| `neuralroute report generate` | List saved results in a Markdown file | `--output` |

Evaluate a model with the same `--seed` and `--n-requests` it was trained with. Otherwise
its training requests can appear in the test split.

### Scenarios

| `--scenario` | Category in `evidence/` |
|---|---|
| `benchmark` | `benchmarks` |
| `dataset_size` | `benchmarks` |
| `ablations` | `ablations` |
| `distribution_shift` | `drift` |
| `degradation` | `drift` |
| `outage` | `failure_cases` |
| `price_shift` | `cost` |

## HTTP API

Start it with `uvicorn neuralroute.api.app:app`. It loads `experiments/models/latest`, or
trains a smaller model on 1,500 simulated requests when that directory is missing.
Interactive documentation is at `/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /route` | Choose a model and return the decision |
| `POST /infer` | Choose a model, run the simulated call and return the outcome |
| `GET /routing/{request_id}` | Look up one of the last 5,000 decisions |
| `GET /models` | Health of every model |
| `GET /models/{model_id}` | Health of one model |
| `GET /health` | The process is running |
| `GET /ready` | The router is loaded |
| `GET /metrics` | Prometheus metrics |

### Request body

`/route` and `/infer` accept the same JSON. Every field is optional.

| Field | Default | Allowed values |
|---|---|---|
| `task_type` | `qa` | `qa`, `code`, `math`, `reasoning`, `structured_output`, `creative`, `summarization` |
| `difficulty` | 0.5 | 0 to 1 |
| `ambiguity` | 0.2 | 0 to 1 |
| `length_tokens` | 200 | 0 to 200,000 |
| `requested_output_tokens` | 180 | 0 to 32,000 |
| `num_instructions` | 1 | 0 to 200 |
| `multi_step` | false | true or false |
| `requires_structured_output` | false | true or false |
| `domain` | `general` | Any text. The router doesn't use it. |
| `max_cost_usd` | none | Excludes models with a higher estimated cost |
| `max_latency_s` | none | Excludes models with a higher estimated latency |
| `min_expected_quality` | none | Excludes models with a lower predicted quality |

Values outside these ranges return HTTP 422. If no model meets the limits,
`selected_model` is `null` and `fallback_reason` is `no_eligible_candidates`.

## Use from Python

```python
from neuralroute.config.routing_config import (
    RouterPolicyConfig,
    RoutingConstraints,
    UtilityWeights,
)
from neuralroute.models.router_model import RouterModel
from neuralroute.routing.context import RoutingContext
from neuralroute.routing.neural_policy import NeuralRoutePolicy
from neuralroute.simulation.model_profiles import default_profiles
from neuralroute.simulation.workload import default_workload, generate_requests

model = RouterModel.load("experiments/models/latest")
policy = NeuralRoutePolicy(model, RouterPolicyConfig(policy_name="neuralroute"))
context = RoutingContext(
    candidates=tuple(default_profiles().values()),
    constraints=RoutingConstraints(blocked_models=("local-strong",)),
    utility_weights=UtilityWeights(lambda_cost=10.0),
)
request = generate_requests(default_workload(), n=1, seed=1)[0]
print(policy.decide(request, context).explain())
```

Limits and weights take effect through `RoutingContext`. The copies inside
`RouterPolicyConfig` are recorded in the decision's configuration hash and don't
change the choice. `confidence_threshold` works the other way round: only the value in
`RouterPolicyConfig` is used.

## Adding a real provider

Implement `ModelProvider` from
[`providers/base.py`](../src/neuralroute/providers/base.py), then wrap it in `ModelClient` for
timeouts, retries and health tracking. This repository has no real adapter, and the
API always builds simulated providers, so connecting one needs code changes. You would also
need a `ModelProfile` for the model, a way to score requests for difficulty, and
real quality measurements for training.
