import pyarrow.parquet as pq
import glob
import time

files = glob.glob("/home/malik/repos/Alpha_zero/external_train/data/converted/*.parquet")
print(f"Merging {len(files)} files into one 200k file...")

merged_count = 0
writer = None

start = time.time()
for f in files:
    table = pq.read_table(f)
    if writer is None:
        writer = pq.ParquetWriter("/home/malik/repos/Alpha_zero/external_train/data/LC0_200k_sample.parquet", table.schema, compression="ZSTD")
    writer.write_table(table)
    merged_count += table.num_rows
    if merged_count >= 200000:
        break

if writer:
    writer.close()

print(f"Merged {merged_count} rows into LC0_200k_sample.parquet in {time.time()-start:.1f}s")
