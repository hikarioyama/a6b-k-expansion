---
id: concept-forward-kl-truncated-support
type: concept
status: synthesized
updated: 2026-07-10
relations:
  - informed_by: source-primary-papers
  - explains: evidence-b2-step-500
  - constrains: decision-b2-continue-to-1000
---

# Forward KL with truncated teacher support

## Primary-source claims

- Token-level forward KL is the standard white-box logit-alignment objective.
- For discrete language-model distributions, simple continuous-distribution
  slogans about forward and reverse KL do not transfer mechanically.
- MiniLLM's reverse-KL gains come from an on-policy system with student sampling,
  teacher-mixed sampling, regularization, length normalization, and an auxiliary
  language-modeling loss. It is not a one-line divergence swap.

Sources: [primary paper index](../sources/primary-papers.md).

## Project inference

B2 caches only the teacher's top-64 support. This represents the distribution head
and discards most of the tail, making forward KL a pragmatic match for the data
that are actually available. It does not prove broad capability preservation.
Reverse or adaptive KL cannot be reconstructed faithfully until retained teacher
probability mass is measured by token and domain.

## Experiment consequence

- Keep forward KL beta 0.5 for the current comparable run.
- Do not treat reverse KL as an isolated drop-in ablation.
- Quantify retained top-64 probability mass before designing another divergence
  experiment.
