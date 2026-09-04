import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

from .board_encoder import BoardEncoder
from .move_encoder import MoveEncoder
from .interactor import Interactor, MoveSelfAttention
from .policy_heads import PolicyHead, CARValueHead

class ContextualPolicy(nn.Module):
    """
    Contextual Action Representation (CAR) Architecture.

    Clean pipeline: Position → CAR → Policy

    CAR is the primary learned representation. It is optimized so that the
    downstream Policy + MCTS pipeline makes better search decisions under a
    fixed budget. There is no residual refinement module.

    Components:
        - board_encoder      : ResNet CNN → board tokens
        - move_encoder       : Legal-move embeddings
        - interactor         : Cross-attention contextualisation
        - move_self_attention: (optional) Move-to-move self-attention
        - policy_head        : CAR → per-move logits
        - value_head         : Attention-pooled CAR → scalar value
    """
    def __init__(self, 
                 in_channels=18, 
                 d_model=128,
                 board_encoder=None,
                 move_encoder=None,
                 cross_attention=None,
                 ffn=None,
                 score_head=None,
                 value_head=None,
                 self_attention=None):
        super().__init__()

        board_encoder = board_encoder or {"num_layers": 4}
        move_encoder = move_encoder or {"embedding_dim": 128, "structural_dim": 24, "tactical_dim": 48, "positional_dim": 32, "semantic_dim": 24, "mixer_hidden_dim": 256, "mixer_layers": 2}
        cross_attention = cross_attention or {"num_layers": 2, "num_heads": 4, "dropout": 0.1}
        ffn = ffn or {"expansion_ratio": 4, "activation": "gelu", "dropout": 0.1}
        score_head = score_head or {"hidden_dim": 128, "num_layers": 2}
        value_head = value_head or {"hidden_dim": 128, "num_layers": 2}
        self_attention = self_attention or {"enabled": True, "num_layers": 1, "num_heads": 4, "dropout": 0.1}

        num_blocks = board_encoder.get("num_layers", 4)
        num_filters = board_encoder.get("num_filters", 96) 

        self.board_encoder = BoardEncoder(
            in_channels=in_channels,
            num_blocks=num_blocks,
            num_filters=num_filters,
            d_model=d_model
        )

        self.move_encoder = MoveEncoder(cfg=move_encoder)

        self.interactor = Interactor(
            cfg_cross_attn=cross_attention,
            cfg_ffn=ffn,
            d_model=d_model
        )

        self.use_self_attention = self_attention.get("enabled", True)
        if self.use_self_attention:
            self.move_self_attention = MoveSelfAttention(
                d_model=d_model,
                n_heads=self_attention.get("num_heads", 4),
                num_layers=self_attention.get("num_layers", 1),
                dropout=self_attention.get("dropout", 0.1)
            )

        self.policy_head = PolicyHead(cfg=score_head, d_model=d_model)
        self.value_head = CARValueHead(
            d_model=d_model,
            hidden_dim=value_head.get("hidden_dim", 256),
            num_layers=value_head.get("num_layers", 2),
        )

    def forward(self, 
                x: torch.Tensor, 
                legal_moves: torch.Tensor, 
                padding_mask: Optional[torch.Tensor] = None, 
                elo: Optional[torch.Tensor] = None, 
                search_budget: Optional[torch.Tensor] = None, 
                return_metrics: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: (B, 18, 8, 8) Board state tensor
            legal_moves: (B, L) Legal move indices
            padding_mask: (B, L) Boolean mask (True for padding)
            elo: (B, 1) Optional player ELO
            search_budget: (B, 1) Optional MCTS search budget N
            return_metrics: bool, whether to compute diagnostic metrics

        Returns:
            logits: (B, L) Policy logits over legal moves
            value:  (B, 1) Position evaluation in [-1, 1]
            metrics: dict of diagnostic tensors
        """
        spatial_features, board_tokens = self.board_encoder(x, elo=elo, search_budget=search_budget)
        move_reps = self.move_encoder(legal_moves)

        if self.use_self_attention:
            move_reps = self.move_self_attention(move_reps, padding_mask)

        car, metrics = self.interactor(move_reps, board_tokens, padding_mask, return_metrics=return_metrics)

        logits = self.policy_head(car)
        value = self.value_head(car, padding_mask=padding_mask)

        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, float('-inf'))

        return logits, value, metrics
