# Model boundary

Native CAR remains in model/. The adapter uses the original 18-plane board and 8064-action vocabulary; its codec maps Elo by the original dataset normalization and keeps conditioning budget independent of search budget. Legacy exported inference omitted Elo (zero); new controlled training explicitly fixes conditioning and must not claim legacy checkpoint inference equivalence.

Shared-input controls are CAR, CAR-Global, CAR-StateValue, CAR-Global-StateValue and SquarePair. SquarePair is an independently implemented square-pair scoring control, not native Chessformer. Global uses a board-pooled query with the same cross-attention parameters; StateValue pools board tokens through the same value-head architecture. Parameter counts and training comparisons must be measured in experiment.

Native Chessformer/Maia3 adapter accepts an external model from the pinned PlyAttention experiment source: https://github.com/fthyco/PlyAttention/tree/ead9fd841dfb1e34dd7ed6fc66ac75aaf297b1bd . It imports native encoding helpers, and requires explicit WDL class ordering. No upstream code or weights were copied; the external source is AGPL-3.0 and its license applies to its use. The upstream model and adapter have not yet been integration-tested. Validate chronological history and mapping against upstream fixtures before training. For fresh training, fix value class semantics in the registered config; do not interpret existing WDL weights without verifying the original order.

Training consumes forward_batch with gradients; search consumes evaluate in inference mode. No checkpoint or result is produced by adding these modules.
