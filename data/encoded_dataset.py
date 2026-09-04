"""
encoded_dataset.py

PyTorch IterableDataset that streams pre-encoded Parquet files.

Each parquet file must have the schema produced by encoding_pipeline.py:
    state  : binary  (1152 float32 packed, 18×8×8)
    policy_stockfish : binary  (8064 float32 packed, one-hot)
    policy_behavior : binary  (8064 float32 packed, one-hot)
    elo    : float32 (in [0, 1])
    value  : float32 (in [-1, 1])

Features
────────
  • Multi-worker safe — files are split across DataLoader workers
  • Fast decoding via numpy.frombuffer (no struct.unpack per-row)
  • Optional per-epoch file shuffle
  • Swallows corrupt files gracefully with a logged warning
"""

import logging
import random
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import chess
from torch.utils.data import IterableDataset

log = logging.getLogger(__name__)

STATE_SIZE  = 1152   
POLICY_SIZE = 8064   
MAX_LEGAL_MOVES = 256

def _build_uci_to_idx():
    files = "abcdefgh"
    ranks = "12345678"
    squares = [f + r for f in files for r in ranks]
    mapping = {}
    idx = 0
    for sq1 in squares:
        for sq2 in squares:
            if sq1 != sq2:
                mapping[sq1 + sq2] = idx
                idx += 1
                if sq2[1] == '1' or sq2[1] == '8':
                    for promo in ['q', 'r', 'b', 'n']:
                        mapping[sq1 + sq2 + promo] = idx
                        idx += 1
    return mapping

UCI_TO_IDX = _build_uci_to_idx()

_POWERS_OF_TWO = 1 << np.arange(64, dtype=np.uint64)

def _decode_state_to_legal_indices(state_input: np.ndarray | torch.Tensor) -> list[int]:
    """Decodes 18x8x8 numpy array or torch Tensor to python-chess board via bitboards and returns legal move indices."""
    if isinstance(state_input, torch.Tensor):
        state_np = state_input.detach().cpu().numpy()
    elif isinstance(state_input, np.ndarray):
        state_np = state_input
    else:
        state_np = np.asarray(state_input, dtype=np.float32)

    board = chess.Board(None)
    flat = (state_np[:12].reshape(12, 64) > 0.5).astype(np.uint64)
    bbs = [int(np.dot(flat[i], _POWERS_OF_TWO)) for i in range(12)]

    board.pawns = bbs[0] | bbs[6]
    board.knights = bbs[1] | bbs[7]
    board.bishops = bbs[2] | bbs[8]
    board.rooks = bbs[3] | bbs[9]
    board.queens = bbs[4] | bbs[10]
    board.kings = bbs[5] | bbs[11]

    w_occ = bbs[0] | bbs[1] | bbs[2] | bbs[3] | bbs[4] | bbs[5]
    b_occ = bbs[6] | bbs[7] | bbs[8] | bbs[9] | bbs[10] | bbs[11]

    board.occupied_co[chess.WHITE] = w_occ
    board.occupied_co[chess.BLACK] = b_occ
    board.occupied = w_occ | b_occ

    board.turn = chess.WHITE if state_np[12, 0, 0] > 0.5 else chess.BLACK

    castling = 0
    if state_np[13, 0, 0] > 0.5: castling |= chess.BB_H1
    if state_np[14, 0, 0] > 0.5: castling |= chess.BB_A1
    if state_np[15, 0, 0] > 0.5: castling |= chess.BB_H8
    if state_np[16, 0, 0] > 0.5: castling |= chess.BB_A8
    board.castling_rights = castling

    ep_sqs = np.flatnonzero(state_np[17] > 0.5)
    if len(ep_sqs) > 0:
        board.ep_square = ep_sqs[0]

    return [UCI_TO_IDX[m.uci()] for m in board.legal_moves]


class EncodedDataset(IterableDataset):
    """
    Streams (state, policy_opt, policy_beh, elo, value) tensors from pre-encoded Parquet files.

    Args:
        encoded_dir : directory containing encoded parquet files.
        shuffle     : if True, shuffle file order and within-batch row order
                      each time __iter__ is called.
        batch_size  : PyArrow read batch size (rows per arrow batch).
        file_list   : optional explicit list of Path objects to use instead of
                      globbing encoded_dir. Used by build_dataloader to create
                      train / val splits without duplicating files on disk.
    """

    def __init__(
        self,
        encoded_dir: str,
        shuffle:     bool = True,
        batch_size:  int  = 4096,
        file_list:   list | None = None,
    ):
        super().__init__()
        self.encoded_dir = Path(encoded_dir)
        self.shuffle     = shuffle
        self.batch_size  = batch_size
        if file_list is not None:
            self.files = list(file_list)
        else:
            self.files = sorted(self.encoded_dir.glob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No parquet files found in {self.encoded_dir}")

    def __len__(self) -> int:
        """Approximate total rows (reads metadata only, no data scan)."""
        total = 0
        for f in self.files:
            try:
                total += pq.ParquetFile(f).metadata.num_rows
            except Exception:
                pass
        return total

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        files = list(self.files)

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            files = files[worker_info.id :: worker_info.num_workers]

        if self.shuffle:
            random.shuffle(files)

        for file_path in files:
            yield from self._iter_file(file_path)

    def _iter_file(
        self, file_path: Path
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        try:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(
                batch_size=self.batch_size,
                columns=["state", "policy_stockfish", "policy_behavior", "elo", "value"],
            ):
                states       = batch["state"].to_pylist()
                policies_opt = batch["policy_stockfish"].to_pylist()
                policies_beh = batch["policy_behavior"].to_pylist()
                elos         = batch["elo"].to_pylist()
                values       = batch["value"].to_pylist()

                if self.shuffle:
                    indices = list(range(len(states)))
                    random.shuffle(indices)
                    states       = [states[i]       for i in indices]
                    policies_opt = [policies_opt[i] for i in indices]
                    policies_beh = [policies_beh[i] for i in indices]
                    elos         = [elos[i]         for i in indices]
                    values       = [values[i]       for i in indices]

                for sb, po, pb, el, v in zip(states, policies_opt, policies_beh, elos, values):
                    state_np = np.frombuffer(sb, dtype=np.float32).copy().reshape(18, 8, 8)

                    legal_indices = _decode_state_to_legal_indices(state_np)
                    if not legal_indices:
                        continue 

                    state_t  = torch.from_numpy(state_np)

                    policy_opt_t = torch.from_numpy(
                        np.frombuffer(po, dtype=np.float32).copy()
                    )

                    policy_beh_t = torch.from_numpy(
                        np.frombuffer(pb, dtype=np.float32).copy()
                    )

                    elo_t    = torch.tensor([el], dtype=torch.float32)
                    value_t  = torch.tensor([v], dtype=torch.float32)

                    L = len(legal_indices)
                    legal_moves_t = torch.zeros(MAX_LEGAL_MOVES, dtype=torch.long)
                    padding_mask_t = torch.ones(MAX_LEGAL_MOVES, dtype=torch.bool)

                    legal_moves_t[:L] = torch.tensor(legal_indices, dtype=torch.long)
                    padding_mask_t[:L] = False


                    opt_target = torch.zeros(MAX_LEGAL_MOVES, dtype=torch.float32)
                    beh_target = torch.zeros(MAX_LEGAL_MOVES, dtype=torch.float32)

                    opt_target[:L] = policy_opt_t[legal_indices]
                    beh_target[:L] = policy_beh_t[legal_indices]


                    opt_sum = opt_target.sum()
                    if opt_sum > 0:
                        opt_target /= opt_sum
                    else:
                        opt_target[:L] = 1.0 / L

                    beh_sum = beh_target.sum()
                    if beh_sum > 0:
                        beh_target /= beh_sum
                    else:
                        beh_target[:L] = 1.0 / L

                    yield state_t, legal_moves_t, padding_mask_t, opt_target, beh_target, elo_t, value_t

        except Exception as e:
            log.warning(f"Skipping corrupt file {file_path.name}: {e}")
