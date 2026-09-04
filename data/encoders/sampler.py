"""
sampler.py

Continuous Phase-Aware Elo-Biased Sampler for Lichess game-position parquet files
(parts 0–133, ply >= 0). Produces a 6M-position dataset.

Core Idea
─────────
The dataset is NOT rebalanced into discrete buckets. Instead, the sampler uses
Weighted Random Sampling (A-Res algorithm) where each position receives a 
continuous, individual sampling weight based on its Elo and Piece Count (phase).

  w_i = b(Elo_i, PieceCount_i)

- Early positions (many pieces): gently biased towards lower Elo.
- Middle positions: near uniform weight.
- Late positions (few pieces): gently biased towards higher Elo.

Output
──────
  datasets/processed/sampled/sample_part_XXXXX.parquet
  Schema: fen, move, avg_elo, ply  (same as raw, ready for encoding_pipeline.py)

Usage (notebook)
────────────────
  from data.encoders.sampler import run_sampler
  run_sampler(
      input_dir  = "/abs/path/to/datasets/processed/positions",
      output_dir = "/abs/path/to/datasets/processed/sampled",
      end_at     = 134,
  )
"""

import random
import logging
import sys
import os
import time
import math
import heapq
import numpy as np
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl


_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


_OUT_SCHEMA = pa.schema([
    pa.field("fen",     pa.string()),
    pa.field("move",    pa.string()),
    pa.field("avg_elo", pa.int32()),
    pa.field("ply",     pa.int64()),
])

ROWS_PER_OUTPUT_FILE = 500_000

EVENT_SCORE = {
    "bullet": 1.0,
    "blitz": 0.8,
    "rapid": 0.4,
    "classical": -1.0,
    "correspondence": -1.0,
    "other": 0.0,
}


def get_piece_count(fen: str) -> int:
    """
    Fast extraction of the total piece count from the FEN string
    without invoking full chess.Board parsing.
    """
    board_part = fen.split(' ', 1)[0]
    return sum(c.isalpha() for c in board_part)


def estimate_dataset_statistics(files: list[Path], include_puzzles: bool = False) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """
    Estimates the dataset's empirical mean and standard deviation for Elo and Piece Count
    by sampling the first parquet file (~500k rows). Also computes a 50-bin probability 
    histogram for the Rarity Compensation factor.
    """
    import statistics

    f = files[0]
    reader = pq.ParquetFile(f)
    elos = []
    pcs = []
    seen_fens = set()

    log.info(f"Estimating dataset statistics from {f.name}...")
    for batch in reader.iter_batches(columns=["fen", "avg_elo", "ply"]):
        fens = batch["fen"].to_pylist()
        batch_elos = batch["avg_elo"].to_pylist()
        plies = batch["ply"].to_pylist()

        for fen, elo, ply in zip(fens, batch_elos, plies):
            if ply < 0 and not include_puzzles:
                continue

            h = hash(fen)
            if h in seen_fens:
                continue
            seen_fens.add(h)

            elos.append(elo)
            pcs.append(get_piece_count(fen))

    if not elos:

        hist = np.ones(50) / 50.0
        bins = np.linspace(600, 3000, 51)
        return 1500.0, 500.0, 17.0, 15.0, hist, bins

    mu_elo = statistics.mean(elos)
    sigma_elo = statistics.stdev(elos) if len(elos) > 1 else 1.0
    mu_pc = statistics.mean(pcs)
    sigma_pc = statistics.stdev(pcs) if len(pcs) > 1 else 1.0


    counts, bins = np.histogram(elos, bins=50, range=(600, 3000))

    counts = counts + 1.0
    elo_hist = counts / counts.sum()

    log.info(f"  └ Elo:        μ = {mu_elo:.1f}, σ = {sigma_elo:.1f}")
    log.info(f"  └ PieceCount: μ = {mu_pc:.1f}, σ = {sigma_pc:.1f}")

    return mu_elo, sigma_elo, mu_pc, sigma_pc, elo_hist, bins


def compute_weight(
    elo: float, piece_count: int, 
    mu_elo: float, sigma_elo: float, 
    mu_pc: float, sigma_pc: float,
    elo_hist: np.ndarray, elo_bins: np.ndarray,
    alpha: float, beta: float, gamma: float
) -> float:
    """
    Computes the continuous bias sampling weight for a position using
    dataset-independent Z-score standardization and Rarity Compensation.

    alpha: Bias Strength
    beta:  Phase Transition Sharpness
    gamma: Rarity Compensation Strength
    """

    E = (elo - mu_elo) / sigma_elo
    P_z = (mu_pc - piece_count) / sigma_pc
    P = math.tanh(beta * P_z)
    b_e_phi = math.exp(alpha * E * P)


    p_bar = 0.02

    bin_idx = np.digitize([elo], elo_bins)[0] - 1
    bin_idx = max(0, min(bin_idx, len(elo_hist) - 1))
    p_e = elo_hist[bin_idx]

    r_e = math.pow(p_bar / p_e, gamma)


    return b_e_phi * r_e


class WeightedReservoirSampler:
    """
    Algorithm A-Res (Weighted Random Sampling)
    Maintains a heap of the top K items by key = u^(1/w).
    """

    def __init__(self, k: int):
        self.k = k
        self.heap: list[tuple[float, int, dict[str, Any]]] = []
        self.min_key = -1.0
        self.counter = 0

    def add(self, row: dict[str, Any], weight: float) -> None:
        if weight <= 0:
            return

        u = 1.0 - random.random()  
        key = math.pow(u, 1.0 / weight)

        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (key, self.counter, row))
            if len(self.heap) == self.k:
                self.min_key = self.heap[0][0]
        elif key > self.min_key:
            heapq.heapreplace(self.heap, (key, self.counter, row))
            self.min_key = self.heap[0][0]

        self.counter += 1

    def all_rows(self) -> list[dict]:
        return [item[2] for item in self.heap]


def run_sampler(
    input_dir:  str = "datasets/processed/positions",
    output_dir: str = "datasets/processed/sampled",
    start_from: int = 0,
    end_at:     int = 152,    
    batch_size: int = 8192,
    seed:       int = 42,
    alpha:      float = 0.15,
    beta:       float = 1.5,
    gamma:      float = 0.15,
    delta:      float = 0.15,
    quota:      int = 3_000_000,
    include_puzzles: bool = True,
):
    """
    Scan raw parquet game files, apply continuous phase-aware weighted random 
    sampling, and write the output parquet files.
    """
    random.seed(seed)

    in_dir  = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.parquet"))[start_from:end_at]
    if not files:
        log.error(f"No parquet files found in {in_dir}[{start_from}:{end_at}]")
        return


    mu_elo, sigma_elo, mu_pc, sigma_pc, elo_hist, elo_bins = estimate_dataset_statistics(files, include_puzzles)

    puzzle_quota = int(quota * 0.07)
    game_quota = quota - puzzle_quota

    game_sampler = WeightedReservoirSampler(game_quota)
    puzzle_sampler = WeightedReservoirSampler(puzzle_quota)

    t_start   = time.time()
    n_scanned = 0
    n_puzzles = 0


    log.info(f"Starting A-Res sampler: {len(files)} files | target {game_quota:,} games, {puzzle_quota:,} puzzles (7%)")
    log.info(f"Hyperparameters: α={alpha}, β={beta}, γ={gamma}")

    for file_idx, f in enumerate(files):
        reader     = pq.ParquetFile(f)
        file_total = reader.metadata.num_rows
        t_file     = time.time()

        cols_to_read = ["fen", "move", "avg_elo", "ply"]
        has_event = "event" in reader.schema.names
        if has_event:
            cols_to_read.append("event")

        for batch in reader.iter_batches(
            batch_size=batch_size,
            columns=cols_to_read,
        ):
            fens     = batch["fen"].to_pylist()
            moves    = batch["move"].to_pylist()
            avg_elos = batch["avg_elo"].to_pylist()
            plies    = batch["ply"].to_pylist()

            if has_event:
                events = batch["event"].to_pylist()
            else:
                events = ["other"] * len(fens)

            for fen, move, avg_elo, ply, event in zip(fens, moves, avg_elos, plies, events):
                n_scanned += 1


                if ply < 0 and not include_puzzles:
                    n_puzzles += 1
                    continue


                if ply < 0:
                    if not include_puzzles:
                        n_puzzles += 1
                        continue

                    pc = get_piece_count(fen)

                    if pc > 24 or avg_elo < 1400:
                        continue


                    E = (avg_elo - mu_elo) / sigma_elo
                    puzzle_bias = (pc - 10) / 10.0
                    b_e_phi = math.exp(1.5 * E * puzzle_bias)


                    p_bar = 0.02
                    bin_idx = np.digitize([avg_elo], elo_bins)[0] - 1
                    bin_idx = max(0, min(bin_idx, len(elo_hist) - 1))
                    p_e = elo_hist[bin_idx]
                    r_e = math.pow(p_bar / p_e, gamma)

                    w = b_e_phi * r_e

                    puzzle_sampler.add({
                        "fen":     fen,
                        "move":    move,
                        "avg_elo": avg_elo,
                        "ply":     ply,
                    }, w)
                    continue
                else:
                    pc = get_piece_count(fen)
                    w = compute_weight(avg_elo, pc, mu_elo, sigma_elo, mu_pc, sigma_pc, elo_hist, elo_bins, alpha, beta, gamma)


                    event_score = EVENT_SCORE.get(str(event).lower(), 0.0)
                    w *= math.exp(delta * event_score)

                game_sampler.add({
                    "fen":     fen,
                    "move":    move,
                    "avg_elo": avg_elo,
                    "ply":     ply,
                }, w)

        elapsed  = time.time() - t_start
        rate     = n_scanned / elapsed if elapsed > 0 else 0
        collected_games = len(game_sampler.heap)
        collected_puzzles = len(puzzle_sampler.heap)
        log.info(
            f"  [{file_idx+1:>3}/{len(files)}] {f.name}  "
            f"scanned {n_scanned:>10,}  "
            f"games {collected_games:,}/{game_quota:,}  "
            f"puzz {collected_puzzles:,}/{puzzle_quota:,}  "
            f"{rate:,.0f} rows/s  "
            f"({time.time()-t_file:.1f}s)"
        )

    log.info(f"\nScan complete in {time.time()-t_start:.1f}s")
    log.info(f"  Scanned: {n_scanned:,}  |  Puzzles skipped: {n_puzzles:,}")


    log.info(f"\nWriting output to {out_dir} ...")


    log.info("Deduplicating the final sample...")
    game_rows = game_sampler.all_rows()
    puzzle_rows = puzzle_sampler.all_rows()

    df_game = pl.DataFrame(game_rows).unique(subset=["fen"]).head(game_quota) if game_rows else pl.DataFrame()
    df_puzzle = pl.DataFrame(puzzle_rows).unique(subset=["fen"]).head(puzzle_quota) if puzzle_rows else pl.DataFrame()

    all_rows = (df_game.to_dicts() if not df_game.is_empty() else []) + (df_puzzle.to_dicts() if not df_puzzle.is_empty() else [])


    if all_rows:
        all_rows = pl.DataFrame(all_rows).unique(subset=["fen"]).to_dicts()

    random.shuffle(all_rows)

    part = 0
    for i in range(0, len(all_rows), ROWS_PER_OUTPUT_FILE):
        chunk = all_rows[i : i + ROWS_PER_OUTPUT_FILE]
        out_path = out_dir / f"sample_part_{part:05d}.parquet"

        table = pa.table(
            {
                "fen":     pa.array([r["fen"]     for r in chunk], type=pa.string()),
                "move":    pa.array([r["move"]    for r in chunk], type=pa.string()),
                "avg_elo": pa.array([r["avg_elo"] for r in chunk], type=pa.int32()),
                "ply":     pa.array([r["ply"]     for r in chunk], type=pa.int64()),
            },
            schema=_OUT_SCHEMA,
        )
        pq.write_table(table, out_path, compression="snappy")
        log.info(f"  Wrote {out_path.name}  ({len(chunk):,} rows)")
        part += 1

    log.info(f"\nDone. {part} files written | {len(all_rows):,} total positions sampled.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Continuous Phase-Aware Sampler for Lichess positions.")
    parser.add_argument("--input-dir",  default="datasets/processed/positions")
    parser.add_argument("--output-dir", default="datasets/processed/sampled")
    parser.add_argument("--start-from", type=int, default=0)
    parser.add_argument("--end-at",     type=int, default=134)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--alpha",      type=float, default=0.15, help="Bias strength")
    parser.add_argument("--beta",       type=float, default=1.5, help="Phase transition sharpness")
    parser.add_argument("--gamma",      type=float, default=0.15, help="Rarity compensation strength")
    parser.add_argument("--delta",      type=float, default=0.0, help="Event-based weight strength")
    parser.add_argument("--quota",      type=int, default=2_500_000, help="Total number of positions to sample")
    parser.add_argument("--include-puzzles", action="store_true", help="Include puzzles (ply < 0) in sampling")
    args = parser.parse_args()
    run_sampler(
        args.input_dir, args.output_dir,
        args.start_from, args.end_at,
        args.batch_size, args.seed,
        args.alpha, args.beta, args.gamma, args.delta,
        args.quota, args.include_puzzles
    )
