import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads, dim_feedforward, dropout):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, move_reps: torch.Tensor, board_tokens: torch.Tensor, move_padding_mask: Optional[torch.Tensor] = None, return_metrics: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_norm = self.norm1(move_reps)

        query_attn_mask = None
        if move_padding_mask is not None:
            S = board_tokens.shape[1]
            n_heads = self.cross_attn.num_heads
            mask_bls = move_padding_mask.unsqueeze(2).expand(-1, -1, S).float() * -1e9
            query_attn_mask = mask_bls.repeat_interleave(n_heads, dim=0)

        attn_out, attn_weights = self.cross_attn(
            query=x_norm,
            key=board_tokens,
            value=board_tokens,
            attn_mask=query_attn_mask,
            need_weights=return_metrics,
            average_attn_weights=False
        )
        x = move_reps + attn_out

        x_norm2 = self.norm2(x)
        ffn_out = self.ffn(x_norm2)
        car = x + ffn_out

        if move_padding_mask is not None:
            car = car.masked_fill(move_padding_mask.unsqueeze(-1), 0.0)

        return car, attn_weights

class Interactor(nn.Module):
    """
    Interactor module that contextualizes move representations using the board state.
    It uses a deep stack of Multi-Head Cross-Attention layers.
    """
    def __init__(self, cfg_cross_attn, cfg_ffn, d_model):
        super().__init__()

        num_layers = cfg_cross_attn.get("num_layers", 6)
        n_heads = cfg_cross_attn.get("num_heads", 8)
        dropout_attn = cfg_cross_attn.get("dropout", 0.1)

        expansion = cfg_ffn.get("expansion_ratio", 4)
        dropout_ffn = cfg_ffn.get("dropout", 0.1)

        dim_feedforward = d_model * expansion


        self.layers = nn.ModuleList([
            CrossAttentionBlock(
                d_model=d_model, 
                n_heads=n_heads, 
                dim_feedforward=dim_feedforward, 
                dropout=dropout_attn
            ) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, move_reps: torch.Tensor, board_tokens: torch.Tensor, move_padding_mask: Optional[torch.Tensor] = None, return_metrics: bool = False) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            move_reps: (B, L, d_model) Queries (legal move representations)
            board_tokens: (B, 64, d_model) Keys and Values (board squares — never padded)
            move_padding_mask: (B, L) boolean mask where True = padded move slot.
                               This is a *query* mask; board tokens are never padded so
                               no key_padding_mask is needed.
            return_metrics: if True, collects per-layer attention entropy statistics
        Returns:
            car: (B, L, d_model) Contextual Action Representations
            metrics: dict of attention statistics (optional)
        """
        x = move_reps
        metrics = {}

        for i, layer in enumerate(self.layers):
            x, attn_weights = layer(x, board_tokens, move_padding_mask, return_metrics)

            if return_metrics and attn_weights is not None:
                with torch.no_grad():
                    eps = 1e-9

                    entropy = -(attn_weights * torch.log(attn_weights + eps)).sum(dim=-1)

                    if move_padding_mask is not None:
                        valid_mask = (~move_padding_mask).unsqueeze(1).float()

                        valid_entropy = (entropy * valid_mask).sum(dim=(0, 2)) / valid_mask.sum().clamp(min=1.0)
                    else:
                        valid_entropy = entropy.mean(dim=(0, 2))

                    for h in range(valid_entropy.shape[0]):
                        metrics[f"attention.layer{i}.head{h}.entropy"] = valid_entropy[h]

                    metrics[f"attention.layer{i}.entropy"] = valid_entropy.mean()

        car = self.final_norm(x)
        return car, metrics

class MoveSelfAttention(nn.Module):
    """
    Self-Attention module over the legal moves.
    Allows moves to compete and share context with each other before policy prediction.
    """
    def __init__(self, d_model, n_heads=4, num_layers=1, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            ) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
            key_padding_mask: (B, L) boolean mask where True indicates padding
        Returns:
            x: (B, L, d_model)
        """
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=key_padding_mask)
        return self.norm(x)
