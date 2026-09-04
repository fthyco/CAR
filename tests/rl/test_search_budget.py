import pytest
import numpy as np
from dataclasses import dataclass

from model.rl.search_budget.allocator import SearchBudgetAllocator, BudgetResult
from model.rl.search_budget.signals import EntropySignal, ConcentrationSignal, ValueCertaintySignal, SearchGainSignal, LegalMovesSignal
from model.rl.search_budget.aggregators import MeanAggregator

def test_entropy_signal():
    signal = EntropySignal()
    policy = np.array([0.5, 0.5, 0.0, 0.0])
    legal_mask = np.array([1, 1, 0, 0])

    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 1.0


    policy = np.array([1.0, 0.0, 0.0])
    legal_mask = np.array([1, 0, 0])
    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 0.0

def test_concentration_signal():
    signal = ConcentrationSignal()
    policy = np.array([0.5, 0.5, 0.0, 0.0])
    legal_mask = np.array([1, 1, 0, 0])

    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 1.0


    policy = np.array([1.0, 0.0])
    legal_mask = np.array([1, 1])
    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 0.0

def test_value_certainty_signal():
    signal = ValueCertaintySignal()
    val = signal.compute(None, 0.9, None)
    assert np.isclose(val, 0.1)

    val = signal.compute(None, 0.0, None)
    assert val == 1.0

def test_search_gain_signal():
    signal = SearchGainSignal(exponent=0.5)
    policy = np.array([0.9, 0.1])
    legal_mask = np.array([1, 1])
    val = signal.compute(policy, 0.0, legal_mask)
    assert 0.0 <= val <= 1.0


    policy = np.array([1.0, 0.0])
    legal_mask = np.array([1, 1])
    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 0.0

def test_legal_moves_signal():
    signal = LegalMovesSignal(k_max=10)
    policy = np.zeros(20)
    legal_mask = np.ones(20)

    val = signal.compute(policy, 0.0, legal_mask)
    assert val == 1.0

def test_allocator():
    signals = [EntropySignal()]
    aggregator = MeanAggregator()
    allocator = SearchBudgetAllocator(
        signals=signals,
        aggregator=aggregator,
        min_searches=10,
        max_searches=110,
        time_cfg={"critical_fraction": 0.1, "critical_multiplier": 0.5}
    )

    policy = np.array([0.5, 0.5])
    legal_mask = np.array([1, 1])


    result = allocator.allocate(policy, 0.0, legal_mask, remaining_time=None)
    assert result.searches == 110
    assert result.raw_budget == 110.0
    assert result.time_multiplier == 1.0


    result2 = allocator.allocate(policy, 0.0, legal_mask, remaining_time=0.05)
    assert result2.searches == 55
