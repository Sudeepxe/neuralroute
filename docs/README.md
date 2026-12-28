# NeuralRoute documentation

[Back to the project README](../README.md)

## Start here

- [Command and API reference](reference.md): commands, endpoints, settings and use from Python.
- [Architecture overview](architecture/overview.md): packages and the path of a request.
- [Operations runbook](operations/runbook.md): running the service and diagnosing decisions.
- [Engineering](engineering.md): CI, checking the published results, security and known gaps.
- [Demo](../demo/README.md): how the browser demo is built, checked and deployed.

## Research

- [Research report](research/report.md): method, results and limitations for every experiment.
- [Supplementary checks](research/supplementary_checks.py): reference policies over ten seeds, recovery
  after an outage, and example decisions. Results are in
  [supplementary_checks.json](research/supplementary_checks.json).
- [Recovery with expiring errors](research/recovery_with_expiry.py): how an age limit on errors
  changes the return to a recovered model. Results are in
  [recovery_with_expiry.json](research/recovery_with_expiry.json).
- [Committed evidence](../evidence): the raw JSON behind each experiment.

## Design decisions

1. [Routing architecture](adr/ADR-001-routing-architecture.md)
2. [Machine learning model](adr/ADR-002-ml-model-choice.md)
3. [Simulator design](adr/ADR-003-simulator-design.md)
4. [Cost model](adr/ADR-004-cost-model.md)
5. [Confidence strategy](adr/ADR-005-confidence-strategy.md)
6. [Fallback architecture](adr/ADR-006-fallback-architecture.md)
7. [Experiment reproducibility](adr/ADR-007-experiment-reproducibility.md)
8. [Observability](adr/ADR-008-observability.md)
9. [Security boundaries](adr/ADR-009-security-boundaries.md)

## Security

- [Threat model](security/threat-model.md): threats, mitigations and what is out of scope.

## README figures

The charts in `docs/assets/readme/` are drawn from committed result files:

```bash
pip install matplotlib
python docs/research/supplementary_checks.py   # optional, about a minute
python docs/assets/readme/build_assets.py
```

`api-docs.png` is a screenshot of the running service, not a generated chart.
