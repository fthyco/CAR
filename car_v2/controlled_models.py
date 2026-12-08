"""Trainable shared-input controls. The original CAR implementation is untouched."""
import math
import chess
import torch
from torch import nn
from model.contextual_policy import ContextualPolicy
from model.policy_heads import CARValueHead
from .encoding import action_vocabulary


def _global_context(interactor, moves, board, padding):
    """Same cross-attention/FFN weights, one board-derived query per layer."""
    x = moves
    for block in interactor.layers:
        query = block.norm1(board.mean(dim=1, keepdim=True))
        context, _ = block.cross_attn(query, board, board, need_weights=False)
        x = x + context
        x = x + block.ffn(block.norm2(x))
        if padding is not None:
            x = x.masked_fill(padding.unsqueeze(-1), 0.)
    return interactor.final_norm(x)


class ControlledCAR(nn.Module):
    """Factorial controls over context specificity and value pooling source."""
    def __init__(self, native: ContextualPolicy, context_mode="action", value_source="action"):
        super().__init__()
        if context_mode not in ("action", "global") or value_source not in ("action", "board"):
            raise ValueError("Unknown architectural control")
        self.native = native
        self.context_mode = context_mode
        self.value_source = value_source

    def forward(self, x, legal_moves, padding_mask=None, elo=None,
                search_budget=None, return_metrics=False):
        m = self.native
        if self.context_mode == "action" and self.value_source == "action":
            return m(x, legal_moves, padding_mask, elo, search_budget, return_metrics)
        if return_metrics:
            raise ValueError("Use explicit representation extraction for controls")
        _, board = m.board_encoder(x, elo=elo, search_budget=search_budget)
        moves = m.move_encoder(legal_moves)
        if m.use_self_attention:
            moves = m.move_self_attention(moves, padding_mask)
        if self.context_mode == "action":
            actions, _ = m.interactor(moves, board, padding_mask)
        else:
            actions = _global_context(m.interactor, moves, board, padding_mask)
        logits = m.policy_head(actions)
        value = (m.value_head(actions, padding_mask=padding_mask)
                 if self.value_source == "action" else m.value_head(board))
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, -torch.inf)
        return logits, value, {}


class SquarePairPolicyValue(nn.Module):
    """Independent square-pair control on the identical CAR board encoder.

    This is not the published/native Chessformer.
    """
    def __init__(self, board_encoder, d_model, head_dim, value_head):
        super().__init__()
        self.board_encoder = board_encoder
        self.source = nn.Linear(d_model, head_dim, bias=False)
        self.destination = nn.Linear(d_model, head_dim, bias=False)
        self.promotion = nn.Linear(d_model, 4, bias=False)
        self.value_head = value_head
        self.scale = math.sqrt(head_dim)
        vocabulary = action_vocabulary()
        self.register_buffer("src", torch.tensor([chess.parse_square(a[:2]) for a in vocabulary]))
        self.register_buffer("dst", torch.tensor([chess.parse_square(a[2:4]) for a in vocabulary]))
        self.register_buffer("promo", torch.tensor(["qrbn".index(a[4]) if len(a)==5 else -1 for a in vocabulary]))

    def forward(self, x, legal_moves, padding_mask=None, elo=None,
                search_budget=None, return_metrics=False):
        if return_metrics:
            raise ValueError("Use explicit representation extraction")
        _, board = self.board_encoder(x, elo=elo, search_budget=search_budget)
        src = self.src[legal_moves]
        dst = self.dst[legal_moves]
        promo = self.promo[legal_moves]
        gather = lambda tensor, index: tensor.gather(1, index.unsqueeze(-1).expand(-1, -1, tensor.size(-1)))
        logits = (gather(self.source(board), src) * gather(self.destination(board), dst)).sum(-1) / self.scale
        promo_logits = gather(self.promotion(board), dst).gather(-1, promo.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        logits = logits + torch.where(promo >= 0, promo_logits, torch.zeros_like(promo_logits))
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, -torch.inf)
        return logits, self.value_head(board), {}


def make_controlled_model(kind: str, **car_kwargs):
    native = ContextualPolicy(**car_kwargs)
    if kind == "CAR":
        return native
    if kind == "CAR-Global":
        return ControlledCAR(native, "global", "action")
    if kind == "CAR-StateValue":
        return ControlledCAR(native, "action", "board")
    if kind == "CAR-Global-StateValue":
        return ControlledCAR(native, "global", "board")
    if kind == "SquarePair":
        d_model = car_kwargs.get("d_model", 128)
        return SquarePairPolicyValue(native.board_encoder, d_model, d_model, native.value_head)
    raise ValueError(f"Unknown model: {kind}")
