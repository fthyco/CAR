import sys
import os

sys.path.insert(0, "/home/malik/repos/Alpha_zero/external_train/converter")
import chunkparser

def test_parse():
    chunk_file = "/home/malik/repos/Alpha_zero/external_train/data/training-run1--20250209-1017/training.1564197952.gz"

    parser = chunkparser.ChunkParser([chunk_file], expected_input_format=3, shuffle_size=1, 
                                     batch_size=1)

    gen = parser.parse()

    for batch in gen:
        print("Got a batch!")
        states, policies, results, q, m = batch
        print("States:", type(states), len(states) if hasattr(states, '__len__') else states)
        print("Policies:", type(policies), len(policies) if hasattr(policies, '__len__') else policies)
        print("Results:", type(results), len(results) if hasattr(results, '__len__') else results)
        print("Q:", type(q), len(q) if hasattr(q, '__len__') else q)
        print("M:", type(m), len(m) if hasattr(m, '__len__') else m)

        break

if __name__ == "__main__":
    test_parse()
