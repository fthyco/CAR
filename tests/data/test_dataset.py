import pytest
import os
import torch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from unittest import mock
import chess

from data.encoded_dataset import EncodedDataset, _build_uci_to_idx, _decode_state_to_legal_indices

def test_build_uci_to_idx():
    mapping = _build_uci_to_idx()
    assert "e2e4" in mapping
    assert "g7g8q" in mapping
    assert len(mapping) > 1000

def test_decode_state_to_legal_indices():
    state_tensor = torch.zeros(18, 8, 8, dtype=torch.float32)

    state_tensor[12, 0, 0] = 1.0


    state_tensor[0, 1, 4] = 1.0


    state_tensor[5, 0, 4] = 1.0


    state_tensor[11, 7, 4] = 1.0

    legal_indices = _decode_state_to_legal_indices(state_tensor)
    assert len(legal_indices) > 0

class TestEncodedDataset:
    def test_dataset_iteration(self, tmp_path):

        schema = pa.schema([
            pa.field("state", pa.binary()),
            pa.field("policy_stockfish", pa.binary()),
            pa.field("policy_behavior", pa.binary()),
            pa.field("elo", pa.float32()),
            pa.field("value", pa.float32()),
        ])


        with mock.patch('data.encoded_dataset._decode_state_to_legal_indices') as mock_decode:
            mock_decode.return_value = [0, 1] 

            state_bytes = np.zeros(1152, dtype=np.float32).tobytes()
            pol_opt = np.zeros(8064, dtype=np.float32).tobytes()
            pol_beh = np.zeros(8064, dtype=np.float32).tobytes()

            table = pa.Table.from_arrays([
                pa.array([state_bytes]),
                pa.array([pol_opt]),
                pa.array([pol_beh]),
                pa.array([0.5]),
                pa.array([1.0]),
            ], schema=schema)

            pq.write_table(table, tmp_path / "test.parquet")

            ds = EncodedDataset(str(tmp_path), shuffle=False)
            assert len(ds) == 1

            for batch in ds:
                state, legal_moves, padding_mask, opt, beh, elo, val = batch
                assert state.shape == (18, 8, 8)
                assert legal_moves.shape == (256,)
                assert padding_mask.shape == (256,)
                assert opt.shape == (256,)
                assert beh.shape == (256,)
                assert elo.item() == 0.5
                assert val.item() == 1.0
                break

    def test_missing_directory(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            EncodedDataset(str(tmp_path / "nonexistent"))

    def test_corrupt_file(self, tmp_path):
        (tmp_path / "corrupt.parquet").write_text("corrupt data")
        ds = EncodedDataset(str(tmp_path))
        items = list(ds)
        assert len(items) == 0
