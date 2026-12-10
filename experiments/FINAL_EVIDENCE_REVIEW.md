# Final evidence review map

Source: completed CAR-final-v1 run 48279785673, tested commit 440d5fb6e060d1696c373efb70e76c337e3dc526. The final JSON is authoritative; earlier checkpoint and policy-value documents describe precursor protocols superseded by FINAL_STUDY.md.

## Priorities for detailed review (not confirmatory claims)

1. Native and frozen longitudinal search quality versus search utility: inspect all checkpoints and budgets, including negative gains. At 8000/400, native Local quality 0.422695 (utility -0.010648), Global 0.438641 (+0.025579), CAR 0.450220 (+0.022342), CAR-Stop 0.436010 (+0.013728). Frozen Global 0.453536 versus frozen CAR 0.434087.
2. Paired temporal contrasts: CAR 8000-4000 at 400 simulations, native +0.025729 [0.004368, 0.050141]; frozen +0.022345 [0.003349, 0.043422]. Both positive across three fitted seeds. These are within-arm changes, not proof of architecture superiority.
3. Factorial policy/value attribution: native 8000/400 CAR-CAR minus Global-Global +0.011579 [-0.005985, 0.030437]; frozen diagonal -0.019449 [-0.039718, -0.000445]. Native policy, value and interaction intervals all include zero. Inspect all timepoints and compute differences before interpretation.
4. Geometry and semantic probes, temporal/cross-model CKA, gradient measures and descriptive partial correlations: inspect seed-level consistency and relationships to search quality and utility conditional on NLL and value error. Do not infer causality from partial correlations.
5. Audit all 840 contrasts; 110 nominal game-cluster 95% intervals exclude zero, without multiplicity adjustment. Avoid cherry-picking; report seed-level variation, negative findings and null intervals.

Protocol limitations: 128 reused positions from 118 games, three fitted seeds; intervals conditional on those seeds; exploratory, not independent confirmation; crossed providers cost two forwards per request; no match-play or scaling claim. No full Jacobians or latent tensors at every leaf.

Review is preliminary; detailed result-by-result interpretation remains separate.
