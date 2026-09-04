"""
tests/rl/test_buffer.py

Tests for ActiveRingBuffer and ParquetSink.
"""
import pytest
import numpy as np
import torch
import pyarrow.parquet as pq
from pathlib import Path
from collections import namedtuple
from unittest.mock import patch, MagicMock

from model.rl.buffer.ring_buffer import ActiveRingBuffer
from model.rl.buffer.parquet_sink import ParquetSink
import data.encoded_dataset

class MockGameRecord:
    def __init__(self, num_moves):
        self.game_id = 1
        self.num_moves = num_moves
        self.states = [np.zeros((18, 8, 8)).tolist() for _ in range(num_moves)]
        self.policies = [np.zeros(8064).tolist() for _ in range(num_moves)]
        self.values = [0.5 for _ in range(num_moves)]

def test_active_ring_buffer():
    record = MockGameRecord(5)

    with patch('fast_core.ChessEnv') as mock_env_cls:
        mock_env = mock_env_cls.return_value

        mock_env.get_legal_moves.return_value = ["e2e4", "e7e5"]
        mock_env.move_to_idx = {"e2e4": 0, "e7e5": 1}

        with patch('fast_core.EnvironmentState.load_from_encoded'):
            buffer = ActiveRingBuffer(capacity=100, batch_size=2)
            assert len(buffer) == 0
            assert not buffer.is_ready(min_samples=10)
            buffer.push_game(record)

    assert len(buffer) == 5

    metrics = buffer.metrics()
    assert metrics["buffer/size"] == 5
    assert metrics["buffer/games_pushed"] == 1
    assert metrics["buffer/total_samples_seen"] == 5


    states, legal_moves, padding_mask, policies, values = buffer.sample_batch(batch_size=2)
    assert states.shape == (2, 18, 8, 8)
    assert legal_moves.shape == (2, data.encoded_dataset.MAX_LEGAL_MOVES)
    assert padding_mask.shape == (2, data.encoded_dataset.MAX_LEGAL_MOVES)
    assert policies.shape == (2, data.encoded_dataset.MAX_LEGAL_MOVES)
    assert values.shape == (2, 1)

def test_active_ring_buffer_not_enough_samples():
    buffer = ActiveRingBuffer(capacity=100, batch_size=10)
    with pytest.raises(ValueError):
        buffer.sample_batch(10)

def test_parquet_sink(tmp_path):
    sink = ParquetSink(parquet_dir=str(tmp_path))
    assert sink.total_games() == 0

    record = MockGameRecord(2)

    out_path = sink.dump_games([record])
    assert out_path.exists()

    assert sink.total_moves() == 2
    assert sink.total_games() == 1

    val_stats = sink.value_stats()
    assert abs(val_stats["selfplay/value_mean"] - 0.5) < 1e-5

    files = sink.list_files()
    assert len(files) == 1


    df = sink.query("SELECT COUNT(*) as cnt FROM selfplay")
    assert df.iloc[0]["cnt"] == 2

def test_parquet_sink_empty(tmp_path):
    sink = ParquetSink(parquet_dir=tmp_path / "test_empty")
    with pytest.raises(ValueError):
        sink.dump_games([])

def test_load_from_parquet_fresh_old_tagging(tmp_path):
    sink = ParquetSink(parquet_dir=str(tmp_path))

    with patch('time.time', side_effect=[100.0, 200.0, 300.0]):
        rec1 = MockGameRecord(10)
        rec1.game_id = 1
        sink.dump_games([rec1])

        rec2 = MockGameRecord(10)
        rec2.game_id = 2
        sink.dump_games([rec2])

        rec3 = MockGameRecord(10)
        rec3.game_id = 3
        sink.dump_games([rec3])

    with patch('fast_core.ChessEnv') as mock_env_cls:
        mock_env = mock_env_cls.return_value
        mock_env.get_legal_moves.return_value = ["e2e4", "e7e5"]
        mock_env.move_to_idx = {"e2e4": 0, "e7e5": 1}

        with patch('fast_core.EnvironmentState.load_from_encoded'):
            buffer = ActiveRingBuffer(capacity=100, batch_size=4)
            loaded = buffer.load_from_parquet(
                parquet_dir=str(tmp_path),
                target_iteration=11,
                num_recent_files=1
            )
            assert loaded == 30

            recent_count = sum(1 for item in buffer._buf if item[5] == 11)
            old_count = sum(1 for item in buffer._buf if item[5] != 11)

            assert recent_count == 10
            assert old_count == 20

            buffer.set_current_iteration(11)
            states, legal_moves, padding_mask, policies, values = buffer.sample_batch(batch_size=4)
            assert states.shape[0] == 4
