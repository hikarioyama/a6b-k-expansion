---
id: knowledge-index
type: index
status: active
updated: 2026-07-10
---

# Research knowledge graph

This directory stores atomic research notes rather than one growing ledger. Each
note separates measured project facts, primary-source claims, inference, and
decisions. Links are relative Markdown links, so the graph works in GitHub,
Obsidian, and plain-text tooling.

## Entry points

- [B2 step-500 evidence](evidence/b2-step-500.md)
- [Sparse routing and preservation](concepts/sparse-routing-preservation.md)
- [Continual training and forgetting](concepts/continual-training-forgetting.md)
- [Forward KL with truncated support](concepts/forward-kl-truncated-support.md)
- [Continue B2 to step 1000](decisions/b2-continue-to-1000.md)
- [Primary paper index](sources/primary-papers.md)

## Graph conventions

- `type: evidence` records a project measurement and its protocol.
- `type: concept` synthesizes primary literature without turning inference into a
  paper claim.
- `type: decision` records an experiment choice, its evidence, and reversal gate.
- `relations` provides machine-readable directed edges using stable note IDs.
- Operational host names, addresses, process IDs, and filesystem paths are not
  part of the research graph.

## Current shortest path

1. Finish paired GSM8K and HumanEval preservation gates for B2 at step 500.
2. Preserve step 750 and step 1000 as comparable exposure points.
3. Evaluate step 1000 against the same frozen stock anchor.
4. Use benchmark deltas plus routing/co-activation measurements to choose among
   early stopping, replay/mixing, or interference-constrained updates.

Training loss alone is not a promotion criterion.
