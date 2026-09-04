import pytest
import os
import random
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.encoders.sampler import (
    get_piece_count,
    estimate_dataset_statistics,
    compute_weight,
    WeightedReservoirSampler,
    run_sampler,
    EVENT_SCORE
)

def test_get_piece_count():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert get_piece_count(fen) == 32
    fen2 = "8/8/8/8/8/8/8/K1k5 w - - 0 1"
    assert get_piece_count(fen2) == 2

def test_estimate_dataset_statistics(tmp_path):

    schema = pa.schema([
        pa.field("fen", pa.string()),
        pa.field("avg_elo", pa.int32()),
        pa.field("ply", pa.int64()),
    ])
    table = pa.Table.from_arrays([
        pa.array(["8/8/8/8/8/8/8/K1k5 w - - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]),
        pa.array([1200, 2000]),
        pa.array([10, 20]),
    ], schema=schema)
    f = tmp_path / "test.parquet"
    pq.write_table(table, f)

    mu_elo, sigma_elo, mu_pc, sigma_pc, elo_hist, bins = estimate_dataset_statistics([f])
    assert mu_elo == 1600.0
    assert sigma_elo > 0
    assert mu_pc == 17.0
    assert sigma_pc > 0
    assert len(elo_hist) == 50
    assert len(bins) == 51

def test_compute_weight():
    elo_hist = np.ones(50) / 50.0
    elo_bins = np.linspace(600, 3000, 51)
    w = compute_weight(1500, 16, 1500, 200, 16, 5, elo_hist, elo_bins, 0.15, 1.5, 0.15)
    assert w > 0

def test_weighted_reservoir_sampler():
    sampler = WeightedReservoirSampler(2)
    sampler.add({"id": 1}, 10.0)
    sampler.add({"id": 2}, 0.5)
    sampler.add({"id": 3}, 20.0)

    rows = sampler.all_rows()
    assert len(rows) <= 2

def test_run_sampler(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    schema = pa.schema([
        pa.field("fen", pa.string()),
        pa.field("move", pa.string()),
        pa.field("avg_elo", pa.int32()),
        pa.field("ply", pa.int64()),
        pa.field("event", pa.string()),
    ])
    table = pa.Table.from_arrays([
        pa.array(["8/8/8/8/8/8/8/K1k5 w - - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]),
        pa.array(["a1a2", "e2e4"]),
        pa.array([1200, 2000]),
        pa.array([10, -5]), 
        pa.array(["blitz", "other"])
    ], schema=schema)
    pq.write_table(table, in_dir / "test.parquet")

    run_sampler(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        start_from=0,
        end_at=1,
        quota=2,
        include_puzzles=True
    )

    out_files = list(out_dir.glob("*.parquet"))
    assert len(out_files) == 1

    res_table = pq.read_table(out_files[0])
    assert len(res_table) > 0
