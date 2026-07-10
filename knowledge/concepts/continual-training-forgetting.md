---
id: concept-continual-training-forgetting
type: concept
status: synthesized
updated: 2026-07-10
relations:
  - informed_by: source-primary-papers
  - supports: decision-b2-continue-to-1000
---

# Continual training and forgetting

## Primary-source claims

- Continual adaptation can improve the new distribution while degrading prior
  knowledge or general-task performance; model scale does not remove the risk.
- Learning-rate re-warming studies find an adaptation/retention trade-off: larger
  peak learning rates can improve downstream loss while worsening upstream loss.
- Replay, re-warming, and re-decay can approach joint retraining in tested
  settings, but results are architecture- and scale-dependent.
- Aggregate scores can hide regressions in reasoning, knowledge, format, or
  reliability.

Sources: [primary paper index](../sources/primary-papers.md).

## Project inference

B2 uses a constant 1e-5 schedule, so duration is the current exposure axis. Step
750 is therefore a useful early-stopping candidate, not only a recovery artifact.
Forward KL to a stock teacher is a functional constraint, but it is not equivalent
to replaying the original data distribution.

## Experiment consequence

- Preserve intermediate checkpoints.
- Evaluate multiple capability axes before promotion.
- Consider a separately controlled replay/mixing arm only after a measured
  preservation failure.
