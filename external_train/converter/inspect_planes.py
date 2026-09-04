import sys
sys.path.insert(0, "/home/malik/repos/Alpha_zero/external_train/converter")
import chunkparser
import numpy as np

def inspect_planes():
    chunk_file = "/home/malik/repos/Alpha_zero/external_train/data/training-run1--20250209-1017/training.1564197952.gz"
    parser = chunkparser.ChunkParser([chunk_file], expected_input_format=3, shuffle_size=1, batch_size=1)

    for batch in parser.parse():
        states, policies, results, q, m = batch
        planes = np.frombuffer(states, dtype=np.float32).reshape(112, 8, 8)

        print("First 12 planes sums (piece counts):")
        for i in range(12):
            print(f"Plane {i}: {np.sum(planes[i])}")

        print("\nLast 10 planes sums:")
        for i in range(102, 112):
            print(f"Plane {i}: {np.sum(planes[i])}")

        break

if __name__ == "__main__":
    inspect_planes()
