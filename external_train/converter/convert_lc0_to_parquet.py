import os
import glob
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/home/malik/repos/Alpha_zero")
from external_train.converter import chunkparser
from external_train.converter.policy_index import policy_index
import fast_core

LC0_DATA_DIR = "/home/malik/repos/Alpha_zero/external_train/data/training-run1--20250209-1017"
OUTPUT_DIR   = "/home/malik/repos/Alpha_zero/external_train/data/converted"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def map_planes(lc0_planes_batch):
    """
    Map a batch of LC0's 112 planes to AlphaZero's 18 planes.
    Shape: (B, 112, 8, 8) -> (B, 18, 8, 8)
    """
    B = lc0_planes_batch.shape[0]
    az_planes = np.zeros((B, 18, 8, 8), dtype=np.float32)
    az_planes[:, 0:12] = lc0_planes_batch[:, 0:12]
    az_planes[:, 12:16] = lc0_planes_batch[:, 104:108]
    az_planes[:, 16] = 1.0 - lc0_planes_batch[:, 108]
    return az_planes

def convert_all():
    gz_files = glob.glob(os.path.join(LC0_DATA_DIR, "*.gz"))
    if not gz_files:
        print(f"No .gz files found in {LC0_DATA_DIR}!")
        return

    print(f"Found {len(gz_files)} chunk files. Converting...")

    env = fast_core.ChessEnv()

    lc0_to_az = np.zeros(1858, dtype=np.int32) - 1
    for lc0_idx, uci_move in enumerate(policy_index):
        az_idx = env.move_to_idx.get(uci_move, -1)
        lc0_to_az[lc0_idx] = az_idx

    for gz_path in gz_files:
        basename = os.path.basename(gz_path).replace('.gz', '.parquet')
        out_path = os.path.join(OUTPUT_DIR, basename)

        parser = chunkparser.ChunkParser([gz_path], expected_input_format=3, shuffle_size=1, batch_size=2048, workers=0)

        count = 0
        writer = None

        gen = parser.inner.sequential_gen()
        gen = parser.inner.tuple_gen(gen)
        gen = parser.inner.batch_gen(gen, allow_partial=True)

        for batch in gen:
            lc0_state_bytes, lc0_policy_bytes, lc0_result_bytes, _, _ = batch

            lc0_states = np.frombuffer(lc0_state_bytes, dtype=np.float32).reshape(-1, 112, 8, 8)
            B = lc0_states.shape[0]

            lc0_policies = np.frombuffer(lc0_policy_bytes, dtype=np.float32).reshape(B, 1858)
            lc0_results = np.frombuffer(lc0_result_bytes, dtype=np.float32).reshape(B, 3)

            az_states = map_planes(lc0_states)

            az_policies = np.zeros((B, 8064), dtype=np.float32)
            valid_mask = lc0_to_az != -1
            valid_lc0_indices = np.where(valid_mask)[0]
            valid_az_indices = lc0_to_az[valid_mask]
            az_policies[:, valid_az_indices] = lc0_policies[:, valid_lc0_indices]

            az_vals = lc0_results[:, 0] - lc0_results[:, 2]

            states_flat = az_states.reshape(-1)
            policies_flat = az_policies.reshape(-1)

            states_array = pa.FixedSizeListArray.from_arrays(states_flat, 18 * 8 * 8)
            policies_array = pa.FixedSizeListArray.from_arrays(policies_flat, 8064)
            values_array = pa.array(az_vals)

            table = pa.Table.from_arrays(
                [states_array, policies_array, values_array],
                names=["state", "policy", "value"]
            )

            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="ZSTD")

            writer.write_table(table)

            count += B
            if count % 10000 == 0:
                print(f"  Processed {count} positions...")

        if writer is not None:
            writer.close()

        print(f"✅ Saved {count} positions to {out_path}")

if __name__ == "__main__":
    convert_all()
