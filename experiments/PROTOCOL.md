# Neural Representations Through the Lens of Search

## Question
How does action-conditioned attention shape the representations learned by upstream CNN layers, and how useful are those representations for downstream search?

## Fixed core
Identical 18-plane state input, residual CNN (four blocks, width 32 in the pilot), group normalization, common board-derived value, legal-action construction from source and destination CNN features, and PUCT. No external Chessformer model, full-move embeddings, move self-attention, Elo/budget neural conditioning or action-derived value in the primary contrast. The legal-action set is shared.

Local uses a shared action MLP. Global adds context via a board-mean query. CAR adds the same context operation using each action token as its query. Global and CAR have identical trainable parameter counts and initial tensors; Local has fewer parameters and is a complementary no-attention control. Equal architecture and initial backbone do not imply that the trained backbone weights remain equal.

## Program
1. Paired training on verified 50k/5k development corpus (Stockfish 16, 8k nodes), seed 42 pilot, 1k steps. Measure predictive quality and runtime; log checkpoints.
2. Freeze each CNN and train identical fresh Local policy and value readouts on each layer separately. Same initial readout tensors and sample order; no backbone updates. Evaluate held-out development positions. This measures decodable utility, not all information in the representation.
3. Use native and common frozen final-layer readouts within the same PUCT. Compare direct quality, search gain and final candidate-set regret, not gain alone. Pilot: 16 fixed development positions, 0/25/50/100 simulations, forced-root Stockfish 32k nodes; no confirmatory claim.
4. Extend paired training across seeds and checkpoints; add random/untrained and common-training controls, layer-wise geometry, semantic probes and matched intervention tests. Assess transfer with common frozen readouts and matched direct quality. Expand search and compute accounting.
5. Isolate search-derived training separately from readout architecture: common fixed search-generated targets first, then matched on-policy search learning as a secondary contrast. The original SL-MCTS system is evidence of feasibility, not yet integrated into this revised core.
6. Independent game-disjoint test; prespecify contrasts/budgets and report seed and game-cluster variation. Previous PlyAttention groups and all development experiments are not independent confirmation.

Historical CAR experiments (T0, T1 and diagnostics) remain at commit fbf38c77a86d49b145dd421e4fdad50c93525678 and associated Actions. The cancelled Chessformer/PlyAttention pilot is preserved in history but no longer part of the active campaign. Original main is unchanged.
