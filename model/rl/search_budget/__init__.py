"""
Adaptive Search Budget Policy (ASBP).

Dynamically allocates MCTS search iterations per move based on
Expected Search Utility — estimating whether additional search is
likely to change the decision, rather than measuring positional
complexity.

Public API
----------
SearchBudgetAllocator   — stateless allocator (core entry point)
BudgetResult            — dataclass returned by allocate()
BudgetSignal            — abstract base class for signals
Aggregator              — abstract base class for aggregation strategies
build_allocator_from_cfg — Hydra factory function
"""
from model.rl.search_budget.signals import (
    BudgetSignal,
    EntropySignal,
    ConcentrationSignal,
    ValueCertaintySignal,
    SearchGainSignal,
    LegalMovesSignal,
)
from model.rl.search_budget.aggregators import (
    Aggregator,
    WeightedMeanAggregator,
    MaxAggregator,
    MeanAggregator,
    GeometricMeanAggregator,
)
from model.rl.search_budget.allocator import (
    SearchBudgetAllocator,
    BudgetResult,
)


SIGNAL_REGISTRY: dict[str, type[BudgetSignal]] = {
    "entropy":          EntropySignal,
    "concentration":    ConcentrationSignal,
    "value_certainty":  ValueCertaintySignal,
    "search_gain":      SearchGainSignal,
    "legal_moves":      LegalMovesSignal,
}


AGGREGATOR_REGISTRY: dict[str, type[Aggregator]] = {
    "weighted_mean":   WeightedMeanAggregator,
    "max":             MaxAggregator,
    "mean":            MeanAggregator,
    "geometric_mean":  GeometricMeanAggregator,
}


def build_allocator_from_cfg(cfg) -> SearchBudgetAllocator:
    """
    Construct a SearchBudgetAllocator from a Hydra / OmegaConf config node.

    Expected config layout (``cfg.mcts.search_budget``)::

        enabled: true
        base_searches: 200
        min_searches: 10
        max_searches: 400
        aggregation: weighted_mean
        weights: {entropy: 0.25, ...}
        phase_modulation: {opening: {...}, ...}
        phase_thresholds: {opening: 28, endgame: 14}
        time: {enabled: false, ...}
        signal_params: {legal_moves_cap: 60, search_gain_exponent: 0.5}
    """
    sb = cfg.mcts.search_budget


    signal_params = sb.get("signal_params", {})
    signals: list[BudgetSignal] = []
    for name in sb.get("weights", {}):
        cls = SIGNAL_REGISTRY.get(name)
        if cls is None:
            raise ValueError(f"Unknown signal '{name}'. Available: {list(SIGNAL_REGISTRY)}")
        if name == "legal_moves" and "legal_moves_cap" in signal_params:
            signals.append(cls(k_max=signal_params["legal_moves_cap"]))
        elif name == "search_gain" and "search_gain_exponent" in signal_params:
            signals.append(cls(exponent=signal_params["search_gain_exponent"]))
        else:
            signals.append(cls())


    agg_name = sb.get("aggregation", "weighted_mean")
    agg_cls = AGGREGATOR_REGISTRY.get(agg_name)
    if agg_cls is None:
        raise ValueError(f"Unknown aggregator '{agg_name}'. Available: {list(AGGREGATOR_REGISTRY)}")

    weights = dict(sb.get("weights", {}))
    phase_mod = dict(sb.get("phase_modulation", {}))
    phase_thresholds = dict(sb.get("phase_thresholds", {"opening": 28, "endgame": 14}))

    if agg_name == "weighted_mean":
        aggregator = agg_cls(
            weights=weights,
            phase_modulation={k: dict(v) for k, v in phase_mod.items()},
            phase_thresholds=phase_thresholds,
        )
    else:
        aggregator = agg_cls()


    time_cfg = dict(sb.get("time", {})) if sb.get("time", {}).get("enabled", False) else None

    return SearchBudgetAllocator(
        signals=signals,
        aggregator=aggregator,
        min_searches=sb.get("min_searches", 10),
        max_searches=sb.get("max_searches", 400),
        time_cfg=time_cfg,
    )


__all__ = [
    "SearchBudgetAllocator",
    "BudgetResult",
    "BudgetSignal",
    "Aggregator",
    "EntropySignal",
    "ConcentrationSignal",
    "ValueCertaintySignal",
    "SearchGainSignal",
    "LegalMovesSignal",
    "WeightedMeanAggregator",
    "MaxAggregator",
    "MeanAggregator",
    "GeometricMeanAggregator",
    "build_allocator_from_cfg",
    "SIGNAL_REGISTRY",
    "AGGREGATOR_REGISTRY",
]
