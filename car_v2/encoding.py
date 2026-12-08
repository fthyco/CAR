"""Shared position codec: absolute board coordinates, no learned move IDs."""
from dataclasses import dataclass
import chess
import torch
from .contracts import Position,EvaluationContext

def encode_board(board):
    x=torch.zeros(18,8,8)
    for square,piece in board.piece_map().items():
        x[piece.piece_type-1+(0 if piece.color else 6),chess.square_rank(square),chess.square_file(square)]=1
    x[12].fill_(float(board.turn))
    for plane,flag in enumerate((board.has_kingside_castling_rights(True),
        board.has_queenside_castling_rights(True),board.has_kingside_castling_rights(False),
        board.has_queenside_castling_rights(False)),13):
        x[plane].fill_(float(flag))
    if board.ep_square is not None:
        x[17,chess.square_rank(board.ep_square),chess.square_file(board.ep_square)]=1
    return x

@dataclass(frozen=True)
class BoardBatch:
    board:torch.Tensor
    source:torch.Tensor
    destination:torch.Tensor
    promotion:torch.Tensor
    padding:torch.Tensor
    actions:tuple[tuple[str,...],...]

class BoardCodec:
    def encode(self,positions:tuple[Position,...],context:EvaluationContext,device="cpu"):
        if not positions:raise ValueError("Empty batch")
        boards=[p.board() for p in positions]
        actions=tuple(tuple(sorted(m.uci() for m in b.legal_moves)) for b in boards)
        if any(not a for a in actions):raise ValueError("No legal moves")
        shape=(len(boards),max(map(len,actions)))
        src,dst,promo=(torch.zeros(shape,dtype=torch.long) for _ in range(3))
        padding=torch.ones(shape,dtype=torch.bool)
        for i,row in enumerate(actions):
            for j,a in enumerate(row):
                m=chess.Move.from_uci(a)
                src[i,j],dst[i,j]=m.from_square,m.to_square
                promo[i,j]=(" qrbn".index(a[4]) if len(a)==5 else 0)
            padding[i,:len(row)]=False
        return BoardBatch(torch.stack([encode_board(b) for b in boards]).to(device),
            src.to(device),dst.to(device),promo.to(device),padding.to(device),actions)
