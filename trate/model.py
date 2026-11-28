from __future__ import annotations
from typing import Any

import torch
import torch.nn as nn

from .absolute_encoder import AbsoluteEncoder
from .contour_encoder import ContourEncoder
from .heads import PairRelationHead, TokenHead
from .relation_transformer import RelationAwareTransformer, RelationBiasBuilder
from .relative_encoder import RelativeEncoder
from .structured_tone6 import build_structured_tone6_logits, derived_height_from_structured
from .gated_fusion_reg import GatedFusionReg


class HTRCV3GFSeed3Model(nn.Module):
    """HTRC-v3-GF with optional gate entropy regularization and weak relative dropout hooks."""

    def __init__(
        self,
        abs_dim: int,
        rel_dim: int,
        *,
        hidden_dim: int = 192,
        transformer_layers: int = 5,
        nhead: int = 4,
        ffn_dim: int = 384,
        dropout: float = 0.1,
        max_position: int = 1024,
        contour_conv_channels: int = 96,
        gate_hidden_dim: int = 128,
        gate_use_residual_concat: bool = True,
        rel_branch_dropout_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.abs_encoder = AbsoluteEncoder(abs_dim, hidden_dim, dropout=dropout)
        self.rel_encoder = RelativeEncoder(rel_dim, hidden_dim, dropout=dropout)
        self.contour_encoder = ContourEncoder(
            hidden_dim=hidden_dim,
            conv_channels=contour_conv_channels,
            dropout=dropout,
        )

        self.gated_fusion = GatedFusionReg(
            hidden_dim=hidden_dim,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            use_residual_concat=gate_use_residual_concat,
            rel_branch_dropout_cfg=rel_branch_dropout_cfg,
        )

        self.bias_builder = RelationBiasBuilder(nhead=nhead, hidden_dim=max(8, hidden_dim // 8))
        self.encoder = RelationAwareTransformer(
            d_model=hidden_dim,
            nhead=nhead,
            num_layers=transformer_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
            max_position=max_position,
        )

        self.height_head = TokenHead(hidden_dim, 4, dropout=dropout)
        self.contour_head = TokenHead(hidden_dim, 3, dropout=dropout)
        self.register_head = TokenHead(hidden_dim, 2, dropout=dropout)
        self.pair_head = PairRelationHead(hidden_dim, dropout=dropout)

    def forward(
        self,
        abs_features: torch.Tensor,
        rel_features: torch.Tensor,
        contour_features: torch.Tensor,
        contour_voiced_mask: torch.Tensor,
        mask: torch.Tensor,
        bias_median: torch.Tensor,
        bias_rank: torch.Tensor,
        bias_pos: torch.Tensor,
        pair_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        abs_h = self.abs_encoder(abs_features)
        rel_h = self.rel_encoder(rel_features)
        contour_h = self.contour_encoder(contour_features, contour_voiced_mask)

        token_h, gate_weights, gate_aux = self.gated_fusion(
            abs_h,
            contour_h,
            rel_h,
            token_mask=mask,
        )

        rel_bias = self.bias_builder(
            median_logf0=bias_median,
            percent_rank=bias_rank,
            normalized_position=bias_pos,
            token_mask=mask,
        )
        enc_h = self.encoder(token_h, token_mask=mask, rel_bias=rel_bias)

        height_logits = self.height_head(enc_h)
        contour_logits = self.contour_head(enc_h)
        register_logits = self.register_head(enc_h)
        pair_logits = self.pair_head(enc_h, pair_index=pair_index)

        tone6_logits_structured = build_structured_tone6_logits(register_logits, contour_logits)
        derived_height_dist = derived_height_from_structured(register_logits, contour_logits)

        return {
            "height_logits": height_logits,
            "contour_logits": contour_logits,
            "register_logits": register_logits,
            "pair_logits": pair_logits,
            "tone6_logits_structured": tone6_logits_structured,
            "derived_height_dist": derived_height_dist,
            "gate_weights": gate_weights,
            "rel_dropout_applied_ratio": gate_aux["rel_dropout_applied_ratio"],
        }

    @torch.no_grad()
    def decode_height(self, height_logits: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        pred = torch.argmax(height_logits, dim=-1)
        lengths = mask.long().sum(dim=1).tolist()
        out: list[list[int]] = []
        for i, n in enumerate(lengths):
            out.append((pred[i, :n] + 1).tolist())
        return out
