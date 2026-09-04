import torch
import torch.nn as nn
from typing import Optional, Tuple

class ResidualBlock(nn.Module):
    def __init__(self, num_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(num_filters)
        self.gelu  = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.gelu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.gelu(x + residual)

class BoardEncoder(nn.Module):
    """
    Board Encoder for the Contextual Action Representation architecture.
    Produces both a spatial feature map for the Value Head and positional 
    tokens for the Transformer Interactor.
    """
    def __init__(self, in_channels=18, num_blocks=4, num_filters=96, d_model=128):
        super().__init__()

        self.elo_embedding = nn.Linear(1, 16)
        self.budget_embedding = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU()
        )

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 32, num_filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(num_filters),
            nn.GELU(),
            nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(num_filters),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(num_filters) for _ in range(num_blocks)])

        self.token_proj = nn.Linear(num_filters, d_model) if num_filters != d_model else nn.Identity()
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

    def forward(self, 
                x: torch.Tensor, 
                elo: Optional[torch.Tensor] = None, 
                search_budget: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 18, 8, 8) Board tensor
            elo: (B, 1) or None
            search_budget: (B, 1) or None (raw simulation count N, e.g. 25, 100, 400)
        Returns:
            spatial_features: (B, num_filters, 8, 8) for the Value Head
            board_tokens: (B, 64, d_model) for the Interactor (Queries/Keys/Values)
        """
        B = x.shape[0]

        if elo is None:
            elo = torch.zeros((B, 1), dtype=torch.float32, device=x.device)

        if search_budget is None:
            search_budget = torch.full((B, 1), 100.0, dtype=torch.float32, device=x.device)

        norm_budget = torch.log2(torch.clamp(search_budget, min=1.0) + 1.0) / 10.0

        elo_emb = self.elo_embedding(elo)  
        elo_map = elo_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)

        budget_emb = self.budget_embedding(norm_budget)
        budget_map = budget_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)

        x_augmented = torch.cat([x, elo_map, budget_map], dim=1)

        spatial_features = self.blocks(self.stem(x_augmented))

        tokens = spatial_features.permute(0, 2, 3, 1).reshape(B, 64, -1)
        board_tokens = self.token_proj(tokens) + self.pos_emb

        return spatial_features, board_tokens
