import torch
import torch.nn as nn

class PolicyHead(nn.Module):
    def __init__(self, cfg, d_model):
        super().__init__()

        hidden_dim = cfg.get("hidden_dim", 256)
        num_layers = cfg.get("num_layers", 2)

        layers = []
        in_dim = d_model
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, car):
        """
        Args:
            car: (B, L, d_model) Contextual Action Representations
        Returns:
            logits: (B, L) Raw logits for each legal move
        """
        logits = self.head(car) 
        return logits.squeeze(-1) 

class ValueHead(nn.Module):
    def __init__(self, cfg, num_filters):
        super().__init__()

        hidden_dim = cfg.get("hidden_dim", 256)
        num_layers = cfg.get("num_layers", 2)

        self.conv = nn.Sequential(
            nn.Conv2d(num_filters, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        layers = []
        in_dim = 64 
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Tanh())

        self.mlp = nn.Sequential(*layers)

    def forward(self, spatial_features):
        """
        Args:
            spatial_features: (B, num_filters, 8, 8)
        Returns:
            value: (B, 1) scalar value in [-1, 1]
        """
        x = self.conv(spatial_features)
        return self.mlp(x)

class CARValueHead(nn.Module):
    """
    Value Head that operates on the Contextual Action Representation (CAR).
    Uses Attention Pooling to aggregate move-specific features into a global
    position value, then feeds the pooled vector through a configurable MLP.

    Args:
        d_model:    Input dimension (CAR dimension).
        hidden_dim: Width of each hidden layer in the MLP.
        num_layers: Total number of linear layers (including the final →1 layer).
                    Must be ≥ 1.  Default 2 → Linear(d_model→hidden_dim) + Linear(hidden_dim→1).
    """
    def __init__(self, d_model: int, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.attn = nn.Linear(d_model, 1, bias=False)

        layers = []
        in_dim = d_model
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)

    def forward(self, car: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        attn_logits = self.attn(car).squeeze(-1)
        if padding_mask is not None:
            attn_logits = attn_logits.masked_fill(padding_mask, float('-inf'))

        attn_weights = torch.softmax(attn_logits, dim=-1)

        pooled = torch.bmm(attn_weights.unsqueeze(1), car).squeeze(1)

        return self.mlp(pooled)
