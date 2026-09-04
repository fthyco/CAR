import torch
import torch.nn as nn

class MoveEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.d_model = cfg.get("embedding_dim", 128)

        self.tactical_emb   = nn.Embedding(8064, cfg.get("tactical_dim", 48))
        self.positional_emb = nn.Embedding(8064, cfg.get("positional_dim", 32))
        self.structural_emb = nn.Embedding(8064, cfg.get("structural_dim", 24))
        self.semantic_emb   = nn.Embedding(8064, cfg.get("semantic_dim", 24))

        concat_dim = (cfg.get("structural_dim", 24) + 
                      cfg.get("tactical_dim", 48) + 
                      cfg.get("positional_dim", 32) +
                      cfg.get("semantic_dim", 24))

        mixer_dim = cfg.get("mixer_hidden_dim", 256)
        mixer_layers = cfg.get("mixer_layers", 2)

        layers = []
        in_dim = concat_dim
        for i in range(mixer_layers):
            out_dim = mixer_dim if i < mixer_layers - 1 else self.d_model
            layers.append(nn.Linear(in_dim, out_dim))
            if i < mixer_layers - 1:
                layers.append(nn.GELU())
            in_dim = out_dim

        layers.append(nn.LayerNorm(self.d_model))
        self.mixer = nn.Sequential(*layers)

    def forward(self, action_indices):
        """
        Args:
            action_indices: Tensor of shape (B, L) containing legal move indices (0..8063)
        Returns:
            move_representations: Tensor of shape (B, L, d_model)
        """
        t = self.tactical_emb(action_indices)
        p = self.positional_emb(action_indices)
        s = self.structural_emb(action_indices)
        m = self.semantic_emb(action_indices)

        concat = torch.cat([s, t, p, m], dim=-1)

        return self.mixer(concat)
