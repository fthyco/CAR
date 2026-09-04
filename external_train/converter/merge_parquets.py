import pyarrow.parquet as pq
import pyarrow.dataset as ds
import time

print("Scanning 19,443 tiny parquet files...")
start = time.time()
dataset = ds.dataset("/home/malik/repos/Alpha_zero/external_train/data/converted", format="parquet")
print("Writing massive combined parquet file...")
pq.write_table(dataset.to_table(), "/home/malik/repos/Alpha_zero/external_train/data/LC0_full_dataset.parquet", compression="ZSTD")
print(f"Done in {time.time() - start:.2f} seconds!")
