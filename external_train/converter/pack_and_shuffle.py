import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import numpy as np
from pathlib import Path
import random
import time
import gc

INPUT_DIR = Path("external_train/data/converted")
OUTPUT_DIR = Path("external_train/data/shuffled")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    files = list(INPUT_DIR.glob("*.parquet"))
    print(f"Found {len(files)} tiny parquet files.")

    random.shuffle(files)

    CHUNK_SIZE = 50000 

    tables_list = []
    current_rows = 0
    chunk_idx = 0
    total_written = 0

    t0 = time.time()

    for i, f in enumerate(files):
        table = pq.read_table(f)
        tables_list.append(table)
        current_rows += table.num_rows

        if current_rows >= CHUNK_SIZE or i == len(files) - 1:
            print(f"Packing chunk {chunk_idx:05d} with {current_rows} rows...")

            big_table = pa.concat_tables(tables_list)

            indices = np.random.permutation(big_table.num_rows)
            shuffled_table = big_table.take(pa.array(indices))

            out_path = OUTPUT_DIR / f"sample_part_{chunk_idx:05d}.parquet"
            pq.write_table(shuffled_table, out_path, compression="ZSTD")

            total_written += big_table.num_rows
            chunk_idx += 1

            del big_table
            del shuffled_table
            del indices
            tables_list = []
            current_rows = 0
            gc.collect()

    print(f"✅ Successfully packed and shuffled {total_written} positions into {chunk_idx} files.")
    print(f"Time taken: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
