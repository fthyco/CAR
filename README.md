# CAR — Neural Representations Through the Lens of Search

Study how action-conditioned readouts shape the representations learned by the same residual CNN, and whether these representations support downstream search.

- Local: shared square-pair action constructor and MLP.
- Global: add an action-independent board context using the same attention parameters as CAR.
- CAR: action-specific board cross-attention.
- Identical board encoder, board-derived value head, position encoding and PUCT.
- Frozen encoder transfer: fit identical fresh readouts to the learned CNNs.
- The initial experiment uses common Stockfish supervision; search-derived learning is a later controlled factor, not an implemented feature of the new core.

The original system remains in main and Git history. This branch is the simplified reusable research core.

## Final study

- [Final protocol](experiments/FINAL_STUDY.md) supersedes the precursor [checkpoint](experiments/CHECKPOINT_STUDY.md) and [policy–value](experiments/POLICY_VALUE_STUDY.md) protocols.
- [Artifact manifest](experiments/final_archive_manifest.json) and [review map](experiments/FINAL_EVIDENCE_REVIEW.md).
- [Completed final run](https://github.com/fthyco/CAR/actions/runs/48279785673). Raw artifacts have finite retention.

- [Verified final evidence JSON](experiments/results/final-evidence.json).
