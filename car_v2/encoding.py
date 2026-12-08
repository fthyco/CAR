"""Native CAR tensor codec, separate from domain and model logic."""
from dataclasses import dataclass
from functools import lru_cache
import chess
import torch
from .contracts import EvaluationContext, Position


@lru_cache(maxsize=1)
def action_vocabulary():
    # Legacy C++ ordering: file-major squares, then destination and promotions.
    squares = [f + r for f in "abcdefgh" for r in "12345678"]
    actions = []
    for src in squares:
        for dst in squares:
            if src == dst:
                continue
            actions.append(src + dst)
            if dst[1] in "18":
                actions.extend(src + dst + p for p in "qrbn")
    assert len(actions) == 8064
    return tuple(actions)


@lru_cache(maxsize=1)
def _action_ids():
    return {action: i for i, action in enumerate(action_vocabulary())}


def encode_board(board: chess.Board) -> torch.Tensor:
    x = torch.zeros(18, 8, 8, dtype=torch.float32)
    for square, piece in board.piece_map().items():
        plane = piece.piece_type - 1 + (0 if piece.color else 6)
        x[plane, chess.square_rank(square), chess.square_file(square)] = 1
    x[12].fill_(float(board.turn == chess.WHITE))
    for plane, flag in enumerate((
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ), 13):
        x[plane].fill_(float(flag))
    if board.ep_square is not None:
        x[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1
    return x


@dataclass(frozen=True)
class CARBatch:
    board: torch.Tensor
    move_ids: torch.Tensor
    padding: torch.Tensor
    elo: torch.Tensor
    budget: torch.Tensor
    actions: tuple[tuple[str, ...], ...]


class CARCodec:
    """Explicit Elo conversion follows the original dataset preprocessing.

    Fixed width 256 matches the original export. Dynamic width is optional.
    """
    def __init__(self, fixed_width: int | None = 256):
        self.fixed_width = fixed_width

    def encode(self, positions: tuple[Position, ...], context: EvaluationContext,
               device="cpu") -> CARBatch:
        if not positions:
            raise ValueError("Empty batch")
        boards = [p.board() for p in positions]
        actions = tuple(tuple(sorted(m.uci() for m in b.legal_moves)) for b in boards)
        if any(not row for row in actions):
            raise ValueError("Cannot encode an empty legal move set")
        width = max(map(len, actions)) if self.fixed_width is None else self.fixed_width
        if width < max(map(len, actions)):
            raise ValueError("Legal actions exceed model width")
        ids = torch.zeros((len(positions), width), dtype=torch.long)
        padding = torch.ones_like(ids, dtype=torch.bool)
        index = _action_ids()
        for i, row in enumerate(actions):
            ids[i, :len(row)] = torch.tensor([index[a] for a in row])
            padding[i, :len(row)] = False
        # Original CAR accepts a single average player Elo, normalized to [0,1].
        elo = max(0., min(1., ((context.self_elo + context.opponent_elo) / 2 - 600.) / 2400.))
        return CARBatch(
            torch.stack([encode_board(b) for b in boards]).to(device),
            ids.to(device), padding.to(device),
            torch.full((len(positions), 1), elo, device=device),
            torch.full((len(positions), 1), float(context.conditioning_budget), device=device),
            actions,
        )
