# CAR v2 — Architecture and invariants

Status: design baseline, not an implementation or a verification report.
Original source: `00e465125e224610cff83a15bd6b191cb3d3683a` (main).
Research direction: *Neural Representations Through the Lens of Search*.

## Branch boundaries

- `main`: historical original implementation, unchanged.
- `v2`: reusable neural models, environment, evaluator contracts, search, instrumentation, build and core verification.
- `experiment`: derives from verified v2 revisions; experimental interventions, protocols, evaluation, analysis and generated evidence. Experiments must not alter the baseline silently.

## Dependency design

```
domain (position, history, legal UCI actions)
    ^                      ^
    |                      |
model adapters         search engine
    |                      |
    +--> evaluator contract <---+
              ^
       composed evaluators
              ^
       experiment drivers
```

The search engine consumes an evaluator, not a particular neural model or checkpoint format. Domain code has no dependency on model, search or experiment code. Model adapters may use domain and evaluator contracts; analysis consumes immutable records. The dependency diagram describes the intended design, not existing functionality.

## Responsibilities and contracts

| Component | Responsibility |
|---|---|
| Domain | Complete legal state, move history, UCI identity, legal actions, transition, terminal outcome |
| Neural model | Native architecture and native input/output semantics; preserve original learned parameters and names |
| Adapter | Native encoding, strict checkpoint loading, explicit policy and value conversions, conditioning, capability declaration |
| Evaluator | Return legal-action priors and a finite scalar value in the side-to-move perspective; never silently invent a value |
| Composition | Select independent policy and value providers by identity; avoid unnecessary duplicate calls |
| Search | PUCT, expansion, backup, deterministic tie-break, budget and termination; no model-specific logic |
| Telemetry | Read-only immutable events and snapshots; no influence on selection or random draws |
| Representation access | Named native stages, aligned action IDs and explicit masks; distinguish square features from action tokens |
| Experiment | Configurations, interventions, paired evaluation, statistical inference and evidence |

Proposed semantic types (language-neutral; implementation signatures will be covered by tests):
- Position: board plus sufficient game history; FEN alone cannot reconstruct repetition or a history-dependent input.
- EvaluationContext: explicit native conditioning (including CAR Elo and conditioning budget), evaluator identity, execution settings.
- Evaluation: unique legal UCI actions, normalized nonnegative finite priors in that order, finite side-to-move value in [-1,1]. Logits and WDL conversion belong to the adapter. Terminal states are handled by the domain without a neural call.
- SearchConfig: simulation limit, PUCT rule, noise, seed, cache policy, stopping rules, deterministic tie-breaking. Conditioning budget is **not** the simulation limit.
- SearchSnapshot: simulation index, root edge priors/visits/Q (document perspective), selected action, depth, actual neural evaluations/cache hits, terminal counters.
- RepresentationRecord: position identity, model/checkpoint identity, layer/stage, tensor shape, legal action IDs, validity mask, provenance. Unsupported extraction is explicit.

Cache keys must include evaluator identity, all input-relevant position/history and context, and intervention identity; clear or isolate caches across changes. Never infer model signatures by swallowing runtime errors. Checkpoint incompatibility, unavailable value, non-finite outputs and invalid moves fail closed. Instrumentation must preserve baseline outputs.

## Source audit: findings and decisions

| Source | Decision / finding |
|---|---|
| model/contextual_policy.py, board_encoder.py, move_encoder.py, interactor.py, policy_heads.py | Keep CAR math and parameter layout. Board encoder includes Elo and budget conditioning; both policy and value depend on contextual action tokens. Add access through explicit instrumentation only after parity tests. Named embedding tables are learned lookup tables, not independently proven semantic concepts. |
| core/chess_env.*, state.*, validator.*, zobrist.* | Reuse native implementation subject to legal move, history, terminal and perspective verification against an independent oracle. Existing board encoding is 18 planes; other models require their own native encoders. |
| model/rl/mcts_core/mcts.* | Split native model inference from tree logic. Current engine accepts a TorchScript path, tries multiple signatures, binds conditioning to num_searches and caches by position hash. search and search_trajectory contain overlapping search logic. Preserve original behavior as a legacy reference; corrections must be explicit and tested, not presented as numerical parity. |
| model/sl/trainer.py | Existing export supplies Elo=None and explicit budget; raw state_dict and exported models require separate capability checks. Keep training paths outside the new inference study. |
| data/encoders/value_encoder.py | Existing engine evaluator catches exceptions and substitutes zero. Research reference must report failures explicitly, never use silent draws. |
| rebuild_fast_core.sh | References absent setup_fast_core.py. Restore reproducible native build before claiming runtime validation. |
| notebooks/evals | Historical reference, not a production dependency. Existing benchmark uses raw budget zero and variable search conditioning; separate these factors in new comparisons. |
| tests/ | Reuse relevant tests; add independent invariants and deterministic fixtures. Existing tests are not evidence of a passing build at the audited revision. |

Additional review targets: legal action mask handling, terminal/promotion/castling/repetition semantics, value perspective and FPU, cache correctness, checkpoint schedule validation, root visit accounting, tie-breaking, conditioning and evaluator failure behavior. These are verification targets, not all confirmed defects.

## Implementation sequence and gates

1. Inventory actual checkpoint files, model configs, training objectives, format and hash; identify whether policy/value are trained and whether native intermediate features are accessible. No fabricated weights or value heads.
2. Restore native build; run legacy tests and record baseline behavior, including independent chess-state verification. Record existing failures rather than modifying them invisibly.
3. Implement explicit domain/evaluator/adapter contracts; keep original CAR forward and checkpoint names unchanged. Validate native vs adapter outputs and export parity over fixed inputs and legal action orders.
4. Provide a deterministic reference search and separate evaluator from optimized search. Verify sign, visits, terminal handling, budget counts and synthetic tree traces; compare with legacy engine where semantics match. Document intentional behavior changes separately.
5. Add Chessformer adapter only for verified compatible native inputs and trained outputs. Policy-only weights may be used for representation studies or common-value policy controls, not native policy/value comparisons.
6. Add immutable representation/telemetry access; compare enabled vs disabled outputs and traces. Verify budget-conditioning isolation and cache separation.
7. Freeze a verified v2 commit before importing the reusable core into experiment. Keep experiment protocols, interventions and generated results out of v2.

## Scientific constraints

No new neural training in the initial study. A comparison of independently trained systems is not an isolated architectural causal effect. Paired existing PlyAttention controls are supplementary evidence; their policy-only training does not validate a value head. Use within-model interventions with matched perturbation controls and common evaluator combinations; reserve general design claims for independent confirmation. No claim of architectural superiority or empirical result is made by this document.
