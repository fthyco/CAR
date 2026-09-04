"""
encoding_pipeline.py

Orchestrator for encoding the raw Lichess positions parquet dataset into
tensors ready for supervised training (Phase 1).

Pipeline per row:
    fen  → board_encoder  → state  (binary, 1152 float32, via fast_core)
    move → move_encoder   → policy (binary, 8064 float32, one-hot via numpy)
    fen  → value_encoder  → value  (float32 in [-1,1], via Stockfish depth=7)

Usage (from a notebook or terminal):

    from data.encoders.encoding_pipeline import run
    run(
        input_dir  = "datasets/processed/positions",
        output_dir = "datasets/processed/encoded",
        stockfish  = "stockfish_binary",
        depth      = 7,
        sample     = 1,    # set to 0 to process all files
        batch_size = 2048,
    )
"""

import struct
import logging
import sys
import os
import time
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch          
import fast_core

from data.encoders.board_encoder import encode_fen
from data.encoders.move_encoder  import san_to_idx, policy_bytes, soft_policy_bytes, ACTION_SIZE
from data.encoders.value_encoder import ValueEncoder

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


_SCHEMA = pa.schema([
    pa.field("state",  pa.binary()),
    pa.field("policy_stockfish", pa.binary()),
    pa.field("policy_behavior", pa.binary()),
    pa.field("elo",    pa.float32()),
    pa.field("value",  pa.float32()),
    pa.field("is_puzzle", pa.bool_()),
])


def process_file(
    in_path:      Path,
    out_path:     Path,
    value_encoder: ValueEncoder,
    batch_size:   int = 2048,
    temperature:  float = 1.0,
) -> tuple[int, int]:
    """Encode one parquet file. Returns (n_encoded, n_skipped)."""
    reader     = pq.ParquetFile(in_path)
    total_rows = reader.metadata.num_rows
    writer     = None
    n_ok, n_skip, batch_num = 0, 0, 0
    t_file_start = time.time()

    log.info(f"  ┌ {in_path.name}  ({total_rows:,} rows)")

    for batch in reader.iter_batches(batch_size=batch_size, columns=["fen", "move", "ply", "avg_elo"]):
        fens  = batch["fen"].to_pylist()
        moves = batch["move"].to_pylist()
        plies = batch["ply"].to_pylist()
        avg_elos = batch["avg_elo"].to_pylist()
        batch_num += 1
        t_batch = time.time()

        states, policies_stockfish, policies_behavior, elos, values, is_puzzles = [], [], [], [], [], []
        for fen, san_beh, ply, avg_elo in zip(fens, moves, plies, avg_elos):


            try:
                state = encode_fen(fen)
            except Exception:
                n_skip += 1
                continue


            board = chess.Board(fen)
            idx_beh = san_to_idx(board, san_beh)
            if idx_beh == -1:
                n_skip += 1
                continue
            pol_beh = policy_bytes(idx_beh)


            if ply < 0:
                val, _, _ = value_encoder.evaluate_top_k(fen, k=1, temperature=temperature)
                idx_opt = san_to_idx(board, san_beh)
                if idx_opt == -1:
                    n_skip += 1
                    continue
                pol_opt = policy_bytes(idx_opt)
            else:
                val, opt_moves, opt_probs = value_encoder.evaluate_top_k(fen, k=5, temperature=temperature)
                indices = [san_to_idx(board, m) for m in opt_moves]


                valid = [(idx, p) for idx, p in zip(indices, opt_probs) if idx != -1]
                if not valid:
                    n_skip += 1
                    continue

                indices, probs = zip(*valid)

                total = sum(probs)
                if total == 0:
                    n_skip += 1
                    continue
                probs = [p / total for p in probs]
                pol_opt = soft_policy_bytes(list(indices), list(probs))


            elo_norm = max(0.0, min(1.0, (avg_elo - 600.0) / 2400.0))

            states.append(state)
            policies_stockfish.append(pol_opt)
            policies_behavior.append(pol_beh)
            elos.append(elo_norm)
            values.append(val)
            is_puzzles.append(bool(ply < 0))
            n_ok += 1

        if not states:
            continue

        out_batch = pa.record_batch(
            [pa.array(states,   type=pa.binary()),
             pa.array(policies_stockfish, type=pa.binary()),
             pa.array(policies_behavior, type=pa.binary()),
             pa.array(elos,   type=pa.float32()),
             pa.array(values,   type=pa.float32()),
             pa.array(is_puzzles, type=pa.bool_())],
            schema=_SCHEMA,
        )
        if writer is None:
            writer = pq.ParquetWriter(out_path, _SCHEMA)
        writer.write_batch(out_batch)


        elapsed      = time.time() - t_file_start
        rows_done    = n_ok + n_skip
        rows_per_sec = rows_done / elapsed if elapsed > 0 else 0
        pct          = 100.0 * rows_done / total_rows if total_rows > 0 else 0
        eta_sec      = (total_rows - rows_done) / rows_per_sec if rows_per_sec > 0 else 0
        eta_str      = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
        batch_secs   = time.time() - t_batch
        log.info(
            f"  │  batch {batch_num:>4}  "
            f"{rows_done:>8,}/{total_rows:,} ({pct:5.1f}%)  "
            f"{rows_per_sec:,.0f} rows/s  "
            f"batch {batch_secs:.1f}s  "
            f"ETA {eta_str}"
        )

    elapsed_total = time.time() - t_file_start
    log.info(f"  └ Done in {elapsed_total:.1f}s — {n_ok:,} encoded | {n_skip:,} skipped")

    if writer:
        writer.close()
    return n_ok, n_skip


def _process_file_worker(args):
    """Global worker function for multiprocessing Pool."""
    in_path, out_dir, stockfish, depth, batch_size, temperature = args
    out_path = Path(out_dir) / in_path.name

    if out_path.exists():
        log.info(f"  {in_path.name}: already exists, skipping.")
        return 0, 0

    with ValueEncoder(engine_path=stockfish, depth=depth) as ve:
        return process_file(in_path, out_path, ve, batch_size, temperature)


def run(
    input_dir:  str = "datasets/processed/sampled",
    output_dir: str = "datasets/processed/encoded",
    stockfish:  str = "./stockfish_binary",
    depth:      int = 7,
    sample:     int = 0,
    start_from: int = 0,
    end_at:     int = 0,
    batch_size: int = 2048,
    temperature: float = 1.0,
    workers:    int = 0,
):
    """
    Main entry point — call this from a notebook or CLI.

    Args:
        input_dir  : folder containing raw parquet files (fen, move, ...)
        output_dir : folder to write encoded parquet files to
        stockfish  : path to the Stockfish binary
        depth      : Stockfish search depth for value evaluation
        sample     : if > 0, only process the first N files (for testing)
        start_from : start from this file index (inclusive). e.g. 134 for puzzles
        end_at     : stop at this file index (exclusive). e.g. 147 for puzzles only.
                     0 means process until the end.
        batch_size : rows per read batch
        workers    : number of concurrent processes. 0 = auto (cpu_count - 2)
    """
    in_dir  = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.parquet"))


    if end_at > 0:
        files = files[start_from:end_at]
    elif start_from > 0:
        files = files[start_from:]


    if sample > 0:
        files = files[:sample]

    if not files:
        log.error(f"No parquet files found in {in_dir}")
        return

    log.info(f"Starting encoding: {len(files)} file(s) | Stockfish depth={depth} | files [{start_from}:{end_at or 'end'}]")

    worker_args = [(f, out_dir, stockfish, depth, batch_size, temperature) for f in files]
    total_ok, total_skip = 0, 0

    import multiprocessing as mp
    num_workers = workers if workers > 0 else max(1, mp.cpu_count() - 2)
    log.info(f"Launching {num_workers} concurrent Stockfish instances...")

    with mp.Pool(num_workers) as pool:
        for n_ok, n_skip in pool.imap_unordered(_process_file_worker, worker_args):
            total_ok += n_ok
            total_skip += n_skip

    log.info(f"\nDone. Total: {total_ok:,} encoded | {total_skip:,} skipped")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir",  default="datasets/processed/sampled")
    parser.add_argument("--output-dir", default="datasets/processed/encoded")
    parser.add_argument("--stockfish",   default="./stockfish_binary")
    parser.add_argument("--depth",       type=int, default=7)
    parser.add_argument("--sample",      type=int, default=0)
    parser.add_argument("--start-from",  type=int, default=0,
                        help="Start from this file index (inclusive). e.g. 134 for puzzles.")
    parser.add_argument("--end-at",      type=int, default=0,
                        help="Stop at this file index (exclusive). 0 = process until end.")
    parser.add_argument("--batch-size",  type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--workers",     type=int, default=0,
                        help="Number of concurrent processes (0 = auto).")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir, args.stockfish, args.depth,
        args.sample, args.start_from, args.end_at, args.batch_size, args.temperature, args.workers)
