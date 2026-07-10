---
id: evidence-b2-step-500
type: evidence
status: measured
updated: 2026-07-10
relations:
  - supports: decision-b2-continue-to-1000
  - informs: concept-forward-kl-truncated-support
  - informs: concept-continual-training-forgetting
---

# B2 at step 500

## Intervention

- Base: Qwen3.6-35B-A3B, native router top-k 8.
- Evaluation target: router top-k 32.
- Trainable surface: selected-expert residual deltas; router frozen.
- Objective: cross-entropy plus forward KL at beta 0.5.
- Teacher cache: top-64 token support from the native top-k 8 model.
- Trainable parameters: 2,620,391,424 across 80 delta tensors.
- Packed corpus: 22,238 blocks, sequence length 7168, fixed seed 5934875.

## Measurements

- Step-500 evaluation loss: 0.66595 after a monotonic recorded loss decline.
- A resume probe reached step 502 with evaluation loss 0.6664 and learning rate
  1e-5.
- Historical transfer anchor on MMLU, n=600:
  - stock base at k8: 0.8467;
  - B2 at k32: 0.8417;
  - paired difference: statistically unresolved.

## Interpretation limits

- An unresolved paired difference is not proof of equivalence.
- Falling training/evaluation loss does not establish retention on math, coding,
  or agentic tasks.
- Frozen routing means score changes cannot by themselves establish healthy
  utilization or co-activation of the newly active experts.

## Required follow-up

- Paired GSM8K and HumanEval gates under the same protocol and hardware anchor.
- Per-layer utilization and co-activation measurements when feasible.
- Comparison of step 750 and step 1000 if the longer exposure regresses.
