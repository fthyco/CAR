"""
Parquet Sink — periodic historical dump of self-play games.

Writes GameRecord batches to Parquet files using pyarrow.
The files are queryable via DuckDB through the existing PositionWarehouse.

Schema per row (one row = one move):
    game_id     : uint64
    move_number : int32
    state       : binary  (1152 float32 = 18*8*8, little-endian packed)
    policy      : binary  (8064 float32, little-endian packed)
    value       : float32
    timestamp   : int64   (Unix epoch seconds)

Usage:
    sink = ParquetSink(parquet_dir="data/selfplay")
    path = sink.dump_games(game_records)          # returns Path of written file
    df   = sink.query("SELECT COUNT(*) FROM selfplay")
"""
from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Sequence

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np


_SCHEMA = pa.schema([
    pa.field("game_id",     pa.uint64()),
    pa.field("move_number", pa.int32()),
    pa.field("state",       pa.binary()),   
    pa.field("policy",      pa.binary()),   
    pa.field("value",       pa.float32()),
    pa.field("timestamp",   pa.int64()),
])


class ParquetSink:
    """
    Writes self-play games to partitioned Parquet files and exposes
    a DuckDB query interface for historical analysis.
    """

    def __init__(self, parquet_dir: str = "data/selfplay") -> None:
        self.parquet_dir = Path(parquet_dir)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)

        self._duckdb = duckdb.connect()
        self._register_glob()


    def dump_games(self, game_records: Sequence) -> Path:
        """
        Write a batch of fast_core.GameRecord objects to a Parquet file.

        Returns the Path of the written file.
        """
        if not game_records:
            raise ValueError("game_records is empty — nothing to dump")

        ts = int(time.time())
        out_path = self.parquet_dir / f"games_{ts}.parquet"


        game_ids:     list[int]   = []
        move_numbers: list[int]   = []
        states:       list[bytes] = []
        policies:     list[bytes] = []
        values:       list[float] = []
        timestamps:   list[int]   = []

        for rec in game_records:
            for move_idx, (state, policy, value) in enumerate(
                zip(rec.states, rec.policies, rec.values)
            ):
                game_ids.append(rec.game_id)
                move_numbers.append(move_idx)

                states.append(np.array(state, dtype=np.float32).tobytes())
                policies.append(np.array(policy, dtype=np.float32).tobytes())
                values.append(float(value))
                timestamps.append(ts)

        table = pa.table(
            {
                "game_id":     pa.array(game_ids,     type=pa.uint64()),
                "move_number": pa.array(move_numbers, type=pa.int32()),
                "state":       pa.array(states,       type=pa.binary()),
                "policy":      pa.array(policies,     type=pa.binary()),
                "value":       pa.array(values,       type=pa.float32()),
                "timestamp":   pa.array(timestamps,   type=pa.int64()),
            },
            schema=_SCHEMA,
        )

        pq.write_table(table, out_path, compression="snappy")

        self._register_glob()
        return out_path


    def query(self, sql: str):
        """
        Run arbitrary SQL over all Parquet files via DuckDB.

        The virtual table 'selfplay' is available in all queries.

        Example:
            sink.query("SELECT COUNT(*) FROM selfplay")
            sink.query("SELECT AVG(value) FROM selfplay WHERE game_id > 1000")
        """
        return self._duckdb.execute(sql).df()

    def total_moves(self) -> int:
        """Total number of moves stored across all Parquet files."""
        try:
            result = self._duckdb.execute("SELECT COUNT(*) FROM selfplay").fetchone()
            return int(result[0]) if result else 0
        except duckdb.Error:
            return 0

    def total_games(self) -> int:
        """Total unique game IDs stored."""
        try:
            result = self._duckdb.execute(
                "SELECT COUNT(DISTINCT game_id) FROM selfplay"
            ).fetchone()
            return int(result[0]) if result else 0
        except duckdb.Error:
            return 0

    def value_stats(self) -> dict:
        """Mean/std of outcome values — useful for monitoring value head calibration."""
        try:
            row = self._duckdb.execute(
                "SELECT AVG(value), STDDEV(value) FROM selfplay"
            ).fetchone()
            return {"selfplay/value_mean": float(row[0] or 0), "selfplay/value_std": float(row[1] or 0)}
        except duckdb.Error:
            return {"selfplay/value_mean": 0.0, "selfplay/value_std": 0.0}

    def list_files(self) -> list[Path]:
        """Return all Parquet files currently in the sink directory."""
        return sorted(self.parquet_dir.glob("*.parquet"))


    def _register_glob(self) -> None:
        """Register a DuckDB view that scans all Parquet files in the sink dir."""
        glob_pattern = str(self.parquet_dir / "*.parquet")


        if not list(self.parquet_dir.glob("*.parquet")):
            return


        self._duckdb.execute(
            f"CREATE OR REPLACE VIEW selfplay AS "
            f"SELECT * FROM read_parquet('{glob_pattern}')"
        )
