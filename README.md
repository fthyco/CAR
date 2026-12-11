# CAR — Neural Representations Through the Lens of Search

This branch preserves the controlled CNN representation study: Local, Global, CAR and CAR-Stop, with native and common frozen readouts and shared PUCT search. It contains all three completed campaigns, their exact aggregate results, original source code and provenance. The final study reuses the first campaign's checkpoints and held-out search positions; it is not an independent replication.

| Study | Protocol | Original aggregate | Source run |
|---|---|---|---|
| Full campaign (P2–P8) | [Protocol](experiments/PROTOCOL.md) | [campaign-evidence.json](experiments/results/campaign-evidence.json) | [48051374352](https://github.com/fthyco/CAR/actions/runs/48051374352) |
| Final longitudinal and factorial study | [Protocol](experiments/FINAL_STUDY.md) | [final-evidence.json](experiments/results/final-evidence.json) | [48279785673](https://github.com/fthyco/CAR/actions/runs/48279785673) |

| Prospective confirmation | [Protocol](experiments/TMLR_CONFIRMATION.md) | [tmlr-confirmation.json](experiments/results/tmlr-confirmation.json) | [48576589074](https://github.com/fthyco/CAR/actions/runs/48576589074) |

## Evidence and reproducibility

- [Confirmation manifest](experiments/confirmation_manifest.json) and [archive receipt](experiments/results/confirmation-archive-verification.json): exact new-game aggregate and 102 original source ZIPs in the same draft release.
- [Canonical manifest](experiments/evidence_manifest.json): run provenance, source code and workflow Git blob hashes, aggregate SHA-256 digests, and complete artifact inventory.
- [Raw archive receipt](experiments/results/raw-archive-verification.json): verified source ZIPs and release asset hashes. [Input receipt](experiments/results/source-input-verification.json) records upstream datasets after the integrity workflow succeeds.
- [Draft release](https://github.com/fthyco/CAR/releases/tag/untagged-c1b54b89d6d0278bb0e1) (repository-authorized access): original ZIPs, including checkpoints, traces, and representation tensors; split large ZIPs can be reconstructed by concatenating parts in order and checking the source digest. No multi-GB files are committed to Git.
- [Reproduction](experiments/reproduction/): historical workflows (not automatically executed), preservation and audit scripts. The original workflows refer to historical Actions artifacts; for reproduction after expiry, restore the corresponding ZIPs from the release first and adapt the input download steps. The exact source commits are pinned in the manifest.
- Run `python experiments/reproduction/audit_evidence.py` from the checkout for local integrity checks. The evidence-integrity Action additionally checks release asset digests and preserves the original upstream input ZIPs.

The JSONs are unmodified source aggregates, not hand-curated summaries. Their overlapping comparisons must not be counted as independent evidence. No paper drafts or manually duplicated numerical tables are maintained in this branch.
