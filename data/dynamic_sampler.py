import argparse
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import gc
import psutil
import pickle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

def flush_batches(selected_batches, writer, out_file):
    if not selected_batches:
        return writer

    log.info(f"Flushing {len(selected_batches)} batches to disk to free memory...")
    np.random.shuffle(selected_batches)

    if writer is None:
        schema = selected_batches[0].schema
        writer = pq.ParquetWriter(out_file, schema)

    for b in selected_batches:
        if b.num_rows > 0:
            idx = np.arange(b.num_rows)
            np.random.shuffle(idx)
            shuffled_b = b.take(pa.array(idx))
            writer.write_batch(shuffled_b)

    selected_batches.clear()
    gc.collect()
    return writer

def generate_dynamic_seed(
    input_files: list[str],
    output_path: str,
    target_total: int = 50000,
    elo_shift_strength: float = 2.0,
    puzzle_ratio: float = 0.2653,
    seed: int = 42,
    batch_size: int = 8192,
    max_elo: float = 1.0,
    max_batches_in_mem: int = 100,
    memory_file: str = None
):
    """
    Dynamically samples positions by streaming parquet files and early-stopping 
    once the target distribution and capacity are met. Filters for unique states 
    on the fly in batches to conserve memory. Writes in chunks to prevent OOM.
    """
    random.seed(seed)
    np.random.seed(seed)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not input_files:
        log.error("No input files provided.")
        return

    target_puzzles = int(target_total * puzzle_ratio)
    target_games = target_total - target_puzzles

    log.info(f"Targeting {target_puzzles} puzzles and {target_games} normal games.")
    log.info(f"Using early-stop dynamic rejection sampling with chunked writing.")

    collected_puzzles = 0
    collected_games = 0

    selected_batches = []
    seen_states = set()

    if memory_file and Path(memory_file).exists():
        log.info(f"Loading previous seen states from {memory_file}...")
        with open(memory_file, 'rb') as f:
            seen_states = pickle.load(f)
        log.info(f"Loaded {len(seen_states)} previously seen states.")

    writer = None

    t_start = time.time()
    max_w = math.exp(elo_shift_strength * max_elo)

    for fpath in input_files:
        if collected_puzzles >= target_puzzles and collected_games >= target_games:
            break

        log.info(f"Streaming from {fpath} ...")
        f = pq.ParquetFile(fpath)

        for batch in f.iter_batches(batch_size=batch_size):
            if collected_puzzles >= target_puzzles and collected_games >= target_games:
                break

            is_puzzle_arr = batch["is_puzzle"].to_numpy(zero_copy_only=False)
            elos = batch["elo"].to_numpy(zero_copy_only=False)
            states = batch["state"].to_pylist()

            n_rows = batch.num_rows
            mask = np.zeros(n_rows, dtype=bool)

            puzzle_indices = np.where(is_puzzle_arr)[0]
            game_indices = np.where(~is_puzzle_arr)[0]

            if collected_puzzles < target_puzzles and len(puzzle_indices) > 0:
                np.random.shuffle(puzzle_indices)
                for idx in puzzle_indices:
                    if collected_puzzles >= target_puzzles:
                        break
                    st = states[idx]
                    h = hash(str(st))
                    if h not in seen_states:
                        seen_states.add(h)
                        mask[idx] = True
                        collected_puzzles += 1

            if collected_games < target_games and len(game_indices) > 0:
                game_elos = elos[game_indices]
                w = np.exp(elo_shift_strength * game_elos)
                prob = np.clip(w / max_w, 0.0, 1.0)
                u = np.random.rand(len(game_indices))

                accepted = game_indices[u < prob]
                np.random.shuffle(accepted)

                for idx in accepted:
                    if collected_games >= target_games:
                        break
                    st = states[idx]
                    h = hash(str(st))
                    if h not in seen_states:
                        seen_states.add(h)
                        mask[idx] = True
                        collected_games += 1

            if np.any(mask):
                selected_batches.append(batch.filter(pa.array(mask)))

            mem_usage = psutil.virtual_memory().percent
            if len(selected_batches) >= max_batches_in_mem or mem_usage > 85.0:
                log.info(f"Memory at {mem_usage}%. Batch limit {len(selected_batches)}/{max_batches_in_mem}.")
                writer = flush_batches(selected_batches, writer, out_file)

    if selected_batches:
        writer = flush_batches(selected_batches, writer, out_file)

    t_end = time.time()
    log.info(f"Sampling complete in {t_end - t_start:.2f}s.")
    log.info(f"Collected {collected_puzzles} puzzles and {collected_games} games.")

    if collected_puzzles < target_puzzles or collected_games < target_games:
        log.warning(f"Target not met! Shortfall: {target_puzzles - collected_puzzles} puzzles, {target_games - collected_games} games.")

    if writer:
        writer.close()

    if memory_file:
        log.info(f"Saving {len(seen_states)} seen states to {memory_file}...")
        with open(memory_file, 'wb') as f:
            pickle.dump(seen_states, f)

    del seen_states
    gc.collect()

    if out_file.exists():
        log.info(f"Wrote seed to {out_file}")

        saved_table = pq.read_table(out_file, columns=["is_puzzle", "elo"])
        is_puzzle_arr = saved_table.column("is_puzzle").combine_chunks().to_numpy(zero_copy_only=False)
        elo_arr = saved_table.column("elo").combine_chunks().to_numpy(zero_copy_only=False)

        games_elo = elo_arr[~is_puzzle_arr]
        if len(games_elo) > 0:
            log.info(f"Final mean elo for games: {np.mean(games_elo):.4f}")
        else:
            log.info("No games collected, skipping mean elo calculation.")

        log.info(f"Total positions on disk: {saved_table.num_rows}")
        return str(out_file)
    else:
        log.error("No data collected!")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Directory containing archive parquets")
    parser.add_argument("--output-file", required=True, help="Output parquet file path")
    parser.add_argument("--target-total", type=int, default=50000)
    parser.add_argument("--memory-file", default=None, help="Path to pickle file to save/load seen states across epochs")
    args = parser.parse_args()

    input_files = sorted(Path(args.input_dir).glob("*.parquet"))

    generate_dynamic_seed(
        input_files=[str(p) for p in input_files],
        output_path=args.output_file,
        target_total=args.target_total,
        memory_file=args.memory_file
    )
