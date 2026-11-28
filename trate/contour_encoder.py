from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.conv(x))


class ContourEncoder(nn.Module):
    def __init__(self, hidden_dim: int, conv_channels: int = 64, dropout: float = 0.1, blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, conv_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResidualConvBlock(conv_channels, dropout) for _ in range(max(1, blocks))])
        self.out_proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(conv_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, contour_logf0: torch.Tensor, contour_voiced_mask: torch.Tensor) -> torch.Tensor:
        b, t, l = contour_logf0.shape
        x = torch.stack([contour_logf0, contour_voiced_mask], dim=2)
        x = x.reshape(b * t, 2, l)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_proj(h)
        return h.reshape(b, t, -1)
