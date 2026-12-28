# Contributing to NeuralRoute

Thanks for considering a contribution.

## Setup

```bash
git clone <your-fork-url>
cd neuralroute
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Before opening a pull request

Run the checks that CI runs:

```bash
ruff check .
mypy src/neuralroute
bandit -r src/neuralroute -c pyproject.toml -ll
pytest
```

The CLI tests take several minutes because they train and evaluate models. While
you work, `pytest tests/unit tests/property tests/integration tests/api` is much faster.

## Changing routing behaviour

1. Add or update tests. Limits such as blocked models and maximum cost are covered by
   property tests in `tests/property`.
2. Run the affected experiment, for example
   `neuralroute experiment run --scenario benchmark --seed 42`.
3. Include the result in the pull request, even if it got worse.

## Rules for results

- Every published number must come from a run whose output is in the repository.
- Never edit files in `evidence/` by hand. Run the experiment again.
- Experiments overwrite the `_latest.json` files. Commit only the ones your change needs.
- Say when a result comes from the simulator.

## Design decisions

Record significant choices as a new file in `docs/adr/`, following the existing ones:
status, context, decision and consequences.
