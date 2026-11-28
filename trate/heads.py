from __future__ import annotations

import torch
import torch.nn as nn


class TokenHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PairRelationHead(nn.Module):
    """Predict relation for arbitrary pair list.

    Inputs:
      h: [B,T,D]
      pair_index: [B,P,2]
    Output:
      logits: [B,P,3]
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, h: torch.Tensor, pair_index: torch.Tensor) -> torch.Tensor:
        bsz, p, _ = pair_index.shape
        d = h.shape[-1]

        bi = torch.arange(bsz, device=h.device).view(-1, 1).expand(-1, p)
        i_idx = pair_index[..., 0]
        j_idx = pair_index[..., 1]

        h_i = h[bi, i_idx]  # [B,P,D]
        h_j = h[bi, j_idx]
        feat = torch.cat([h_i, h_j, h_i - h_j, h_i * h_j], dim=-1)
        return self.mlp(feat)
