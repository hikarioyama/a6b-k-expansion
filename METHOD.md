# Method

How we widen Qwen3.6-35B-A3B's router from top-8 to top-32, measure the damage, and heal it with a
router-frozen selective expert fine-tune. This document is the "how" and "why" behind the two HTML
reports in [`docs/`](docs/).

Everything below is measured on the base model **Qwen3.6-35B-A3B** (Qwen team): 40 transformer
layers, 256 routed experts + 1 shared expert per MoE layer, native top-8 routing, ~3B active
parameters per token out of 35B total.

---

## 1. Architecture and the k-expansion idea

Each MoE layer scores all 256 experts with a softmax router (computed in fp32), keeps the **top-k**,
and **renormalizes the selected gate weights unconditionally** — renormalization is baked into the
architecture. That last property is the whole story: raising k from 8 to 32 does not merely *add*
experts, it *silently redistributes the entire gate mass* across four times as many slots.

At native top-8, only ~3B of the 35B parameters are active per token. Overriding the router to keep
**top-32** activates roughly **6.6B parameters per token** — the regime we call **"A6B"** — in the
hope of turning latent capacity the checkpoint already contains into active compute. Crucially this
costs **zero new weights**: experts are stored as packed 3D tensors
(`gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]` per layer), so widening k adds
compute but no parameters.

The catch is calibration. The model was **never trained to co-activate** 32 experts. We profiled the
router at k=32 and found that the **added ranks 9–32 carry 54.0% of the renormalized gate mass** —
the "untrained tail" is not cosmetic, it is load-bearing. So the question this project answers with
measurements is:

> When you switch on experts the model never learned to use together, what breaks — and can a light
> fine-tune heal it *without ever touching the router*?

---

## 2. Measurement protocol

The measurement discipline matters more than any single number, so it is stated up front.

- **Paired, same-condition A/B.** Every comparison pits an arm against its own baseline on the
  **same machine**, same prompts, same decoding config. Significance is **exact McNemar** on the
  paired per-item correctness vectors — not an unpaired accuracy-difference test.
- **n = 600 per benchmark** (164 for HumanEval), with a **fixed shuffle seed** so every arm sees the
  same item order and the same subset.
- **Choice-logprob scoring on MMLU.** MMLU is scored by comparing the summed log-probability of each
  answer choice rather than parsing free-form generation. This kills truncation and format bias as a
  confound — a model that "knows" the answer but formats it unusually is not penalized.
- **No-think GSM8K.** GSM8K is run in a no-think mode so the measured quantity is the arithmetic
  answer, not the length or style of the scratch reasoning.
- **Re-measure everything when hardware changes.** Arms are only compared within a single machine. We
  observed **cross-machine shifts of −0.3 to −0.6 pt** on identical weights and configs, so a base
  arm and a patched arm are always re-run together on the same box before their delta is trusted. In
  the reports, Generations 0–1 were measured on **Workstation A (2× RTX PRO 6000)** and Generation 2
  on **Server B (8× RTX PRO 6000 Blackwell)**; each generation's base@k8 was re-measured on its own
  machine.

This is why the reports label each chart with its machine and never compare a number from one box to
a number from another.

---

## 3. The k sweep: monotonic, no sweet spot

Changing **only** the inference-time top-k on the frozen base model (no training), accuracy declines
smoothly at every step on both a knowledge and a math benchmark:

| Benchmark | k = 8 | k = 16 | k = 24 | k = 32 |
| --- | --- | --- | --- | --- |
| MMLU  | 0.8433 | 0.8283 | 0.8150 | 0.8067 |
| GSM8K | 0.8933 | 0.8883 | 0.8783 | 0.8650 |

There is **no sweet spot** at 2–3× the native k where extra experts help before they hurt. Every
step down is paid the moment more untrained expert combinations are switched on, and the noise grows
with the mass of those combinations — a mass that is real (54.0% on ranks 9–32). This monotonic,
sweet-spot-free shape is the central empirical fact that motivates *healing* rather than *searching
for a lucky k*.

---

## 4. Selective expert fine-tuning (ESFT-style)

Rather than retrain the router (which risks routing collapse; see §7) or full-FT the FFNs (too
expensive at this scale), we heal with **selective expert fine-tuning**, in the spirit of
[ESFT — Expert-Specialized Fine-Tuning, Wang et al., 2024, arXiv:2407.01906](https://arxiv.org/abs/2407.01906).

The recipe:

1. **Router profiling.** Run the target corpus through the model at k=32 and count token-level
   routing frequency for every expert, across all 40 layers.
2. **Expert selection.** Keep experts by cumulative routing frequency up to **top-p 0.2** — the
   experts that actually carry the work. This selects **833 of the 10,240 layer-experts**
   (40 layers × 256).
3. **Residual-delta training.** Add trainable **delta** tensors to the selected experts'
   `gate_up`/`down` FFN slices and train **only those deltas** — **2.62B trainable parameters of 35B
   (7.5%)**. The router and every other weight stay frozen. No expert the corpus does not exercise is
   ever touched.
4. **Toggleable artifact.** Because nothing but the deltas changed, turning the deltas *off* returns
   the **exact stock model** — the base checkpoint is never at risk. The deltas ship as a single
   **5.2 GB** artifact that is patched on or off at load time.

### Training configuration

- **8× GPU DDP**, sequence length **7168**.
- **Fused linear cross-entropy** — the vocabulary projection and loss are fused so full logits are
  never materialized, which is what makes 7168-token sequences fit.
- **Adafactor** optimizer (chosen over AdamW: for large expert-selection sets the AdamW optimizer
  state runs the GPUs out of memory).
- **Gradient accumulation** for an effective **16 microbatches per step**.
- **3,150 steps ≈ 0.85 epoch**, ~18 hours of wall time.

---

## 5. Corpus (`mixed_v2`, 428M tokens)

The Generation-2 training corpus is a deliberately mixed, decontaminated blend of **428M tokens**:

| Lane | Share |
| --- | --- |
| Agentic terminal trajectories | 62.2% |
| Coding | 11.9% |
| Tool-calling | 10.9% |
| Math | 9.9% |
| General + knowledge replay | 2.8% |
| SWE-RL-format envelope | 2.2% |

The **knowledge/general replay slice is deliberate forgetting insurance**, and the small
**SWE-RL-format envelope** primes the answer format used later in the reinforcement-learning stage.
The mix is heavily weighted toward agentic terminal use because the north-star benchmark is
Terminal-Bench (§8) — but the diversity across coding / tool-calling / math / knowledge is what keeps
behavior and knowledge moving together during training (§7).

### Decontamination

Training data passes a **hard gate** — the union of several independent filters — against **every**
evaluation benchmark used in this project, scanning **both the user and assistant turns** of each
record:

- **exact-match** against benchmark items;
- **word-level 13-gram** overlap;
- **short-question containment** (a benchmark question appearing verbatim inside a longer record);
- **HumanEval entry-point signature purge** (function signatures of the eval problems);
- **Terminal-Bench instruction-text** match.

This produced **0 residual hits** — nothing survives the gate.

The **knowledge-replay slice is hardened further** by embedding-similarity screening against the
**full MMLU test set** (using `bge-small-en-v1.5`). The threshold is set to the **p99 of MMLU's own
internal nearest-neighbour similarity (0.9922)** — i.e. how similar MMLU questions already are to
*each other* — so anything below it is, by construction, no closer to MMLU than MMLU is to itself.
The **maximum observed cross-similarity was 0.939**, comfortably under the threshold, so **0 replay
examples were dropped**: the replay is near-*domain*, not near-*duplicate*.

Finally, a **language filter** drops any record with ≥10 Japanese/CJK characters, keeping the corpus
monolingual English.

---

## 6. Results: healing across three generations

Each generation is a broader training corpus, and each is measured as the **gap to base@k8** on its
own machine (negative = still below native top-8). Verdicts are exact McNemar at p = 0.05.

| Generation | Corpus | MMLU Δ | MMLU p | Verdict | GSM8K Δ | GSM8K p | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gen 0 | naive k32 (no training) | −3.7 pt | 0.002 | significant loss | −2.8 pt | 0.016 | significant loss |
| Gen 1 | agentic-only ESFT | −3.0 pt | 0.010 | significant loss | −0.8 pt | 0.487 | **tie** |
| Gen 2 | mixed + replay ESFT | −2.0 pt | 0.141 | **tie** | −2.2 pt | 0.263 | **tie** |

(Generation-2 absolute values on Server B: base@k8 MMLU 0.840 / GSM8K 0.887; patch MMLU 0.820 /
GSM8K 0.865.)

The pattern: **each broader corpus removes more of the misalignment.** The agentic-only patch already
heals math to a tie but leaves the knowledge gap significant; adding coding, tool-calling, math and
the small general/knowledge replay is what finally pulls **MMLU into a statistical tie**.

**Healing is demonstrated, not complete.** The MMLU point estimate is still −2.0 pt — no longer
statistically distinguishable from base, but not driven to zero. A checkpoint trajectory makes the
reason concrete: at steps **1200 / 2100 / 3150**, MMLU reads **0.825 / 0.823 / 0.820**. Healing
**saturates by ~38% of training** — this is a **capacity ceiling of the selective deltas**, not a
data-volume problem. More steps on this delta set will not close the remaining gap; a larger
trainable surface or a different objective would be needed.

### What training buys beyond healing

On code (HumanEval, n = 164, max_new 4096, Workstation A), the **agentic patch reaches 0.902** —
above both base@k8 (0.866) and naive k32 (0.841) — and **beats naive k32 with p = 0.041**. The
mechanism is visible in generation length: the agentic patch compresses median generation to ~1/3 the
tokens (median 1,064 vs base's 3,086) while scoring higher. Compression, however, is a knob that can
be over-turned — which is the subject of the next section.

---

## 7. Negative results and hazards

These are the most useful findings in the project, so they are stated prominently.

**(1) A coding-only patch collapsed generation length and lost everywhere.** Training the deltas on a
single-domain (coding) corpus taught the model a *style* — terse code — faster than it taught it to
stay correct. Median generation crashed to **186 tokens**, and accuracy collapsed with it:
**HumanEval 0.762** (the worst of every arm) and **GSM8K 0.820** — *below even naive k32*, with
p = 0.002. The lesson: **SFT transfers answer style before it transfers knowledge.** A single-domain
corpus is how you train a confident, compact, *wrong* model. Corpus diversity is a **safety rail, not
a luxury** — it is the guard against this failure mode, and it is why the Generation-2 mix spans five
domains plus replay.

**(2) Style transfer accumulates with training length — even in the mixed patch.** The mixed patch is
not immune to the same pressure. It still **compressed MBPP generations** (median **531** vs base's
**2852** tokens) and **lost MBPP by −10.2 pt (p < .0001)**, even while **HumanEval stayed at parity**
(0.854 vs 0.878, p = 0.54). Two benchmarks that both "test coding" diverged sharply — the difference
is how much the eval rewards long, explicit generation, which the patch has learned to suppress.
Because this length-compression grows with training length, **an earlier checkpoint may dominate the
final one** on generation-heavy tasks; that evaluation is in progress.

**(3) Why the router stays frozen.** Two reasons beyond cost. First, the deltas are learned *relative
to a specific routing distribution* — freeze it and every delta keeps meaning the same thing at
inference; let it move and the coordinate system shifts underneath the deltas. Second, letting the
router move under SFT/RL is the classic path to **routing collapse**, where a few experts capture all
traffic; a frozen router removes that failure mode entirely.

---

## 8. Roadmap

Supervised mixture-healing is the first stage. The campaign continues:

1. **Rejection fine-tuning** — retrain the deltas on self-generated, execution-verified solutions
   (best-of-n, keep only the correct completions).
2. **GRPO reinforcement learning** — a rule-based **patch-similarity** reward, following the
   [SWE-RL recipe (Wei et al., 2025, arXiv:2502.18449)](https://arxiv.org/abs/2502.18449), for the
   agentic/coding axis.
3. **Terminal-Bench** — the **north-star** agentic benchmark; the whole mix is weighted toward it.

Fast local inference (quantization + speculative decoding) is part of the definition of "done" for
this line of work, but is out of scope for the current reports.

---

## References

- Wang et al., *Let the Expert Stick to His Last: Expert-Specialized Fine-Tuning for Sparse
  Architectural LLMs (ESFT)*, 2024. arXiv:2407.01906.
- Wei et al., *SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software
  Evolution*, 2025. arXiv:2502.18449.
- Benchmarks: MMLU, GSM8K, HumanEval, MBPP, and Terminal-Bench, by their respective authors.
