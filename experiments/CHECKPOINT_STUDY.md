# Longitudinal representation study

Source: completed CAR P2–P8 run 48051374352, commit 77f74942bf0a8057c29ffce9ef1c7637a49e62cd. No backbone or readout retraining. Checkpoints 0, 1000, 4000, 8000; seeds 42, 123, 456; Local, Global, CAR, CAR-Stop. All stored checkpoint hashes and source reports verified. A single shared step-0 frozen readout per seed is reused.

Temporal geometry: linear CKA for every pair of timepoints within each model and layer, and effective rank, covariance spectrum, channel redundancy and spatial variance on the same 1,024 held-out positions. Search: same 128 confirmation positions, every native and available frozen checkpoint, PUCT budgets 0/25/50/100/200/400/800, Stockfish 16 forced root at 32k nodes. Common candidate set spans all times and arms per position. Report raw and final WDL quality, search gain, regrets, Q-MAE, branching and cost. Paired temporal contrasts and CAR–Global frozen contrasts at 400 and 800 with game-cluster bootstrap conditional on the fitted seeds. The analysis is exploratory because the confirmation sample was already examined. No scaling or match-play claim.

The workflow first runs core tests and a real-checkpoint smoke test; 3 geometry and 24 search jobs then generate the final evidence JSON. Retain the reusable script and protocol, remove the one-off workflow from main after successful verification.
