---
id: decision-b2-continue-to-1000
type: decision
status: accepted
updated: 2026-07-10
relations:
  - based_on: evidence-b2-step-500
  - based_on: concept-continual-training-forgetting
  - constrained_by: concept-forward-kl-truncated-support
  - constrained_by: concept-sparse-routing-preservation
---

# Continue B2 from step 500 to step 1000

## Decision

Continue the frozen-router B2 configuration without changing its learning-rate
schedule or KL objective. Preserve step 750 and step 1000 for paired evaluation.

## Rationale

- Step 500 and the resume probe were numerically stable.
- Constant learning rate makes exposure length the clean independent variable.
- Changing schedule, KL direction, replay mix, or router behavior mid-run would
  destroy comparability.
- The literature supports retention monitoring and intermediate checkpoints, not
  promotion from loss alone.

## Promotion gate

- Paired GSM8K and HumanEval preservation results.
- Same-condition stock anchor and decoding protocol.
- Routing/utilization evidence when available.
- No conclusion based solely on a non-significant difference.

## Reversal gate

If step 1000 regresses relative to step 750 or the stock anchor, prefer the earlier
checkpoint and design a separate replay/mixing or interference-constrained arm.
Do not reinterpret the existing forward-KL term as replay.
