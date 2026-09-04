import pytest
import sys
import os
from unittest import mock
import numpy as np
import torch
import pyarrow as pa
import chess


from data.encoders.board_encoder import encode_fen, encode_fen_tensor
from data.encoders.move_encoder import san_to_idx, policy_bytes, soft_policy_bytes, idx_to_uci
import data.encoders.move_encoder
data.encoders.move_encoder.ACTION_SIZE = 8064

from data.encoders.value_encoder import ValueEncoder
from data.encoders.encoding_pipeline import process_file, run, _process_file_worker

class TestBoardEncoder:
    def test_encode_fen(self):
        with mock.patch('data.encoders.board_encoder._ENV') as mock_env:
            mock_env.get_encoded_state.return_value = [0.0] * 1152
            fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            res = encode_fen(fen)
            assert isinstance(res, bytes)
            assert len(res) == 1152 * 4

    def test_encode_fen_tensor(self):
        with mock.patch('data.encoders.board_encoder.encode_fen') as mock_encode:
            mock_encode.return_value = np.zeros(1152, dtype=np.float32).tobytes()
            tensor = encode_fen_tensor("fen")
            assert tensor.shape == (18, 8, 8)
            assert isinstance(tensor, torch.Tensor)

class TestMoveEncoder:
    def test_san_to_idx(self):
        with mock.patch('data.encoders.move_encoder._MOVE_TO_IDX', {'e2e4': 42}):
            board = chess.Board()
            idx = san_to_idx(board, 'e4')
            assert idx == 42


            assert san_to_idx(board, 'invalid') == -1

    def test_policy_bytes(self):
        with mock.patch('data.encoders.move_encoder.ACTION_SIZE', 8064):
            res = policy_bytes(42)
            assert isinstance(res, bytes)
            arr = np.frombuffer(res, dtype=np.float32)
            assert len(arr) == 8064
            assert arr[42] == 1.0

    def test_soft_policy_bytes(self):
        with mock.patch('data.encoders.move_encoder.ACTION_SIZE', 8064):
            res = soft_policy_bytes([1, 2], [0.3, 0.7])
            arr = np.frombuffer(res, dtype=np.float32)
            assert arr[1] == pytest.approx(0.3)
            assert arr[2] == pytest.approx(0.7)

    def test_idx_to_uci(self):
        with mock.patch('data.encoders.move_encoder._IDX_TO_MOVE', {42: 'e2e4'}):
            assert idx_to_uci(42) == 'e2e4'
            assert idx_to_uci(999) == ''

class TestValueEncoder:
    def test_evaluate_and_get_best_move(self):
        with mock.patch('chess.engine.SimpleEngine.popen_uci') as mock_popen:
            mock_engine = mock.MagicMock()
            mock_popen.return_value = mock_engine

            mock_score = mock.MagicMock()
            mock_score.pov.return_value.is_mate.return_value = False
            mock_score.pov.return_value.score.return_value = 400

            mock_engine.analyse.return_value = {
                "score": mock_score,
                "pv": [chess.Move.from_uci("e2e4")]
            }

            with ValueEncoder() as ve:
                val, best_move = ve.evaluate_and_get_best_move(chess.STARTING_FEN)
                assert val == pytest.approx(np.tanh(1.0))
                assert best_move == "e4"

    def test_evaluate_top_k(self):
        with mock.patch('chess.engine.SimpleEngine.popen_uci') as mock_popen:
            mock_engine = mock.MagicMock()
            mock_popen.return_value = mock_engine

            mock_score = mock.MagicMock()
            mock_score.pov.return_value.is_mate.return_value = False
            mock_score.pov.return_value.score.return_value = 0

            mock_engine.analyse.return_value = [
                {"score": mock_score, "pv": [chess.Move.from_uci("e2e4")]},
                {"score": mock_score, "pv": [chess.Move.from_uci("d2d4")]}
            ]

            with ValueEncoder() as ve:
                val, moves, probs = ve.evaluate_top_k(chess.STARTING_FEN, k=2)
                assert val == 0.0
                assert len(moves) == 2
                assert len(probs) == 2
                assert probs[0] == 0.5
                assert probs[1] == 0.5

class TestEncodingPipeline:
    def test_process_file_and_run(self, tmp_path):
        import pyarrow.parquet as pq
        import pyarrow as pa


        schema = pa.schema([
            pa.field("fen", pa.string()),
            pa.field("move", pa.string()),
            pa.field("ply", pa.int64()),
            pa.field("avg_elo", pa.int32()),
        ])

        table = pa.Table.from_arrays([
            pa.array(["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]),
            pa.array(["e4"]),
            pa.array([1]),
            pa.array([1500])
        ], schema=schema)

        in_dir = tmp_path / "in"
        in_dir.mkdir()
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        in_file = in_dir / "test.parquet"
        pq.write_table(table, in_file)

        mock_ve = mock.MagicMock()
        mock_ve.evaluate_top_k.return_value = (0.5, ["e4"], [1.0])

        with mock.patch('data.encoders.encoding_pipeline.encode_fen', return_value=b'0'*1152),             mock.patch('data.encoders.encoding_pipeline.san_to_idx', return_value=42),             mock.patch('data.encoders.encoding_pipeline.ValueEncoder') as mock_ve_cls:

            mock_ve_cls.return_value.__enter__.return_value = mock_ve

            n_ok, n_skip = process_file(in_file, out_dir / "test_out.parquet", mock_ve)
            assert n_ok == 1
            assert n_skip == 0


            run(input_dir=str(in_dir), output_dir=str(out_dir), workers=1, batch_size=1)
            assert (out_dir / "test.parquet").exists()

    def test_process_file_worker(self):
        in_path = mock.MagicMock()
        in_path.name = "test.parquet"
        with mock.patch('data.encoders.encoding_pipeline.Path') as mock_path,             mock.patch('data.encoders.encoding_pipeline.ValueEncoder') as mock_ve,             mock.patch('data.encoders.encoding_pipeline.process_file') as mock_pf:

            mock_path.return_value.__truediv__.return_value.exists.return_value = False
            mock_pf.return_value = (1, 0)

            res = _process_file_worker((in_path, "out", "stockfish", 7, 2048, 1.0))
            assert res == (1, 0)
