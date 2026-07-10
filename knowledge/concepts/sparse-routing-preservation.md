---
id: concept-sparse-routing-preservation
type: concept
status: synthesized
updated: 2026-07-10
relations:
  - informed_by: source-primary-papers
  - constrains: decision-b2-continue-to-1000
---

# Sparse routing and preservation

## Primary-source claims

- Sparse activation can add parameter capacity without proportional active
  compute, but routing, communication, expert capacity, and training stability
  remain central failure modes.
- Sparse Upcycling continues from an existing checkpoint by cloning dense MLP
  weights into experts; randomly initialized experts recover more slowly.
- Branch-Train-MiX shows that routing and load-balancing choices can trade coding
  against math rather than improve every domain uniformly.

Sources: [primary paper index](../sources/primary-papers.md).

## Project inference

These results support continuation from a strong checkpoint, but none directly
validates expanding an already sparse router from k8 to k32. A frozen-router
selected-delta run can improve loss while still using newly active experts poorly.
Benchmark preservation and routing diagnostics are therefore complementary, not
interchangeable.

## Experiment consequence

- Keep GSM8K and HumanEval as separate gates.
- Do not use a math pass as a proxy for coding preservation.
- If the gates move in opposite directions, inspect routing/co-activation before
  changing KL strength or training duration.
