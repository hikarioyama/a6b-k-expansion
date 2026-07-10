# Qwen3.6-35B-A3B → A6B: router k-expansion and selective healing

**Force a top-8 Mixture-of-Experts router to fire 32 experts per token, then heal the resulting
degradation with a router-frozen expert fine-tune — measured, honestly, with paired A/B tests.**

<p align="center">
  <img src="docs/assets/architecture_diagram.png" alt="Stock A3B (top-8) vs our A6B (top-32): the only structural edit is the router's top-k. Added ranks 9-32 carry 54% of the renormalized gate mass." width="720">
</p>

*The whole idea in one picture: identical weights, one routing constant changed. The added experts (orange) are load-bearing — 54% of the gate mass — but were never trained to collaborate. [Interactive version →](docs/arch_a3b_a6b.html)*


This repository is a research log. It documents an ongoing campaign to turn **Qwen3.6-35B-A3B**
(35B total / ~3B active, 256 experts per layer, native top-8 routing) into a **"35B-A6B"** regime by
raising the inference-time router top-k to 32 (~6.6B active params/token, at **zero new weights**),
and then repairing the accuracy it costs. Everything here is a *measured* account — including the
losses and the failure modes, which are the most useful part.

> **Status: ongoing.** Supervised mixture-healing is demonstrated but not complete (point estimates
> are still slightly negative). Rejection fine-tuning, GRPO reinforcement learning, and a
> Terminal-Bench evaluation are in progress — see [Status](#status--ongoing-campaign) below.

---

## The reports

Two self-contained, theme-aware HTML reports (no external assets, inline SVG charts):

| Report | What it covers |
| --- | --- |
| [`docs/arch_a3b_a6b.html`](docs/arch_a3b_a6b.html) | **Architecture & tuning.** What the top-k edit changes inside the MoE block, why the added ranks 9–32 carry 54% of the gate mass, and the residual-delta ESFT recipe step by step. |
| [`docs/healing_report.html`](docs/healing_report.html) | **Measurements.** The monotonic damage curve across k, three healing generations vs base@k8 (with p-values), and the generation-length hazard where SFT transfers *style* before *knowledge*. |
| [`docs/workflow_timeline.html`](docs/workflow_timeline.html) | **Workflow.** A three-node timeline of the healing → probe → branch → RL pipeline: how the diagnosis re-ordered around making the router mobile (joint expert+router training) before deciding whether full-FFN capacity is needed. |
| [`knowledge/README.md`](knowledge/README.md) | **Research knowledge graph.** Atomic, Obsidian-compatible notes connecting project measurements, paper claims, inferences, and experiment decisions. |

There is also a small landing page at [`docs/index.html`](docs/index.html).

### The pipeline at a glance

<p align="center">
  <img src="docs/assets/workflow_timeline.png" alt="Three-node workflow: Terminal-Bench pair → grad-gate → decisive probe (router-mobile joint) → branch (coordination-recovered vs capacity-bound → full-FFN) → RL (GRPO) → Terminal-Bench. Curved arrows show the main spine and cross-lane supply dependencies." width="820">
</p>

*Left→right is time; the three lanes are the compute nodes. The key decision: a single cheap probe with the router **unfrozen** (joint expert+router training, k randomized over {8,16,24,32}, with a base-routing KL anchor) tells us whether the residual ceiling is a **coordination** problem (fixable in the selected experts once the router can move) or a **capacity** problem (needs full-FFN). [Interactive version →](docs/workflow_timeline.html)*

**How to view them.** GitHub renders `.html` files as source, not as pages. To see the reports
rendered, either:

- enable **GitHub Pages** for this repository (Settings → Pages → deploy from branch, `/docs`
  folder) and open `…/index.html`, or
- clone/download the repository and open the `.html` files directly in any browser.

The full written methodology (the "how" and "why") is in [`METHOD.md`](METHOD.md).

---

## Headline findings

All numbers are measured. Comparisons are **paired, same-condition** (base and patch arms evaluated
on the same machine, same prompts), with **exact McNemar** for significance. **n = 600** per
benchmark, except HumanEval (n = 164).

**1. The damage from naive k-expansion is smooth and monotonic — there is no free sweet spot.**
Changing only the router's top-k on the frozen base model, both a knowledge and a math benchmark
decline at every step:

| Benchmark | k = 8 | k = 16 | k = 24 | k = 32 |
| --- | --- | --- | --- | --- |
| MMLU  | 0.8433 | 0.8283 | 0.8150 | 0.8067 |
| GSM8K | 0.8933 | 0.8883 | 0.8783 | 0.8650 |

**2. Selective expert fine-tuning heals the knowledge loss into a statistical tie — without ever
touching the router.** Gap to base@k8 across three successively broader training corpora (negative =
below native top-8):

| Generation | Corpus | MMLU Δ | MMLU p | GSM8K Δ | GSM8K p |
| --- | --- | --- | --- | --- | --- |
| Gen 0 | naive k32 (no training) | −3.7 pt | 0.002 (sig. loss) | −2.8 pt | 0.016 (sig. loss) |
| Gen 1 | agentic-only ESFT | −3.0 pt | 0.010 (sig. loss) | −0.8 pt | 0.487 (tie) |
| Gen 2 | mixed + replay ESFT | −2.0 pt | 0.141 (**tie**) | −2.2 pt | 0.263 (**tie**) |

Healing is **demonstrated, not complete**: the point estimates remain negative, and a checkpoint
trajectory (MMLU 0.825 → 0.823 → 0.820 at steps 1200/2100/3150) shows healing saturates by ~38% of
training — a *capacity ceiling* of the selective deltas, not a data-volume problem.

**3. Beyond healing, the coding axis improves — but generation length is a live hazard.** On
HumanEval (n = 164), the agentic patch reaches **0.902** vs base@k8's 0.866 and naive k32's 0.841,
while compressing median generation to ~1/3 the tokens. Push that compression too far and it breaks:
a **coding-only** patch crushed median generation to **186 tokens** and lost everywhere (HumanEval
0.762; GSM8K 0.820, *below even naive k32*, p = 0.002). **SFT transfers answer style before it
transfers knowledge** — corpus diversity is a safety rail, not a luxury.

---

## Method, in one paragraph

Profile the router on the target corpus at k=32, select the experts that carry the top-p 0.2 of
token routing frequency (**833 of 10,240 layer-experts**), and train **only residual deltas** on
those experts' FFN slices — **2.62B trainable params**, router and everything else frozen. The
deltas are toggleable (turn them off → the exact stock model returns). This is
[ESFT-style](https://arxiv.org/abs/2407.01906) selective fine-tuning. Training data is a mixed,
aggressively decontaminated **428M-token** corpus (agentic terminal trajectories, coding,
tool-calling, math, plus a small general/knowledge replay slice). Full details, the measurement
discipline, and the negative results are in [`METHOD.md`](METHOD.md).

---

## Data sources & credits

- **Agentic terminal trajectories** — derived from NVIDIA's Nemotron Terminal-Corpus.
- **Knowledge / general replay lanes** — subsets of the NVIDIA
  Llama-Nemotron-Post-Training-Dataset (CC-BY-4.0 / ODC-BY subsets, per their respective terms).
- **Benchmarks** — MMLU, GSM8K, HumanEval, MBPP, and Terminal-Bench, by their respective authors.
- **Base model** — Qwen3.6-35B-A3B, by the Qwen team.

All training data passed a hard decontamination gate against every evaluation benchmark used here
(exact-match, word-13-gram, short-question containment, benchmark-signature purge, and — for the
replay slice — embedding-similarity screening against the full MMLU test set). See
[`METHOD.md`](METHOD.md#decontamination) for the exact procedure.

---

## Status — ongoing campaign

This is a snapshot of live work, not a finished model release. What is still running:

- **Rejection fine-tuning** on self-generated, execution-verified solutions (planned).
- **GRPO reinforcement learning** with a rule-based patch-similarity reward, following the
  [SWE-RL](https://arxiv.org/abs/2502.18449) recipe (planned).
- **Terminal-Bench evaluation** — the north-star agentic benchmark (in progress).
- **B2 continual-training study** — extending the selected-expert delta checkpoint from step 500
  toward step 1000 under a frozen schedule, with step 750 retained as an early-stopping candidate.
  The evidence and decision boundary are recorded in the [knowledge graph](knowledge/README.md).
- Continued **MBPP generation-length analysis**: the mixed patch still compresses MBPP generations
  (median 531 vs base 2852 tokens) and loses MBPP by −10.2 pt (p < .0001) while HumanEval stays at
  parity; an earlier checkpoint may dominate the final one (evaluation in progress).

---

## License

Released under the [MIT License](LICENSE). The reports and methodology text are free to read, cite,
and adapt with attribution. Third-party datasets and benchmarks remain under their own licenses (see
credits above).
