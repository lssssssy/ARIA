from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class RelationBiasBuilder(nn.Module):
    """Build per-head pairwise attention bias from relative scalar cues."""

    def __init__(self, nhead: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, nhead),
        )

    def forward(
        self,
        median_logf0: torch.Tensor,
        percent_rank: torch.Tensor,
        normalized_position: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        dm = median_logf0.unsqueeze(2) - median_logf0.unsqueeze(1)
        dr = percent_rank.unsqueeze(2) - percent_rank.unsqueeze(1)
        dp = normalized_position.unsqueeze(2) - normalized_position.unsqueeze(1)
        dist = torch.abs(dp)
        sm = torch.sign(dm)
        feat = torch.stack([dm, dr, dp, dist, sm], dim=-1)  # [B,T,T,5]

        bias = self.net(feat)  # [B,T,T,H]
        pair_valid = token_mask.unsqueeze(2) & token_mask.unsqueeze(1)
        return bias * pair_valid.unsqueeze(-1).to(dtype=bias.dtype)


class RelationSelfAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor, rel_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B,H,T,Dh]

        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]
        if rel_bias is not None:
            rb = rel_bias.permute(0, 3, 1, 2)
            score = score + rb

        key_valid = token_mask.unsqueeze(1).unsqueeze(1)  # [B,1,1,T]
        score = score.masked_fill(~key_valid, torch.finfo(score.dtype).min)

        attn = torch.softmax(score, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)  # [B,H,T,Dh]
        out = out.permute(0, 2, 1, 3).reshape(b, t, d)
        return self.out(out)


class RelationAwareEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = RelationSelfAttention(d_model=d_model, nhead=nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor, rel_bias: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, token_mask=token_mask, rel_bias=rel_bias))
        x = self.norm2(x + self.ff(x))
        return x


class RelationAwareTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float = 0.1,
        max_position: int = 1024,
    ) -> None:
        super().__init__()
        self.pos_enc = SinusoidalPositionEncoding(d_model, max_len=max_position)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [RelationAwareEncoderLayer(d_model, nhead, ffn_dim, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor, rel_bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.dropout(self.pos_enc(x))
        for layer in self.layers:
            h = layer(h, token_mask=token_mask, rel_bias=rel_bias)
        return h
