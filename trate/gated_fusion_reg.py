from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def gate_entropy_from_weights(
    gate_weights: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute mean entropy of gate distribution per token.

    gate_weights: [B, T, 3] softmax weights.
    token_mask: [B, T] optional valid-token mask.
    """
    p = gate_weights.clamp_min(eps)
    ent = -(p * torch.log(p)).sum(dim=-1)
    if token_mask is not None:
        if int(token_mask.sum().item()) == 0:
            return torch.zeros((), dtype=gate_weights.dtype, device=gate_weights.device)
        return ent[token_mask].mean()
    return ent.mean()


def _apply_relative_branch_dropout(
    h_rel: torch.Tensor,
    *,
    enabled: bool,
    p: float,
    mode: str,
    scale_factor: float,
    training: bool,
    token_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply weak branch-level dropout/scaling to relative embedding.

    Returns:
        transformed_h_rel, applied_ratio
    """
    if (not enabled) or (not training) or p <= 0.0:
        ratio = torch.zeros((), dtype=h_rel.dtype, device=h_rel.device)
        return h_rel, ratio

    p = max(0.0, min(1.0, float(p)))
    b, t, _ = h_rel.shape
    drop = torch.rand((b, t, 1), device=h_rel.device) < p

    if token_mask is not None:
        drop = drop & token_mask.unsqueeze(-1)

    if mode == "scale":
        sf = float(scale_factor)
        out = torch.where(drop, h_rel * sf, h_rel)
    else:
        out = torch.where(drop, torch.zeros_like(h_rel), h_rel)

    ratio = drop.float().mean()
    return out, ratio


class GatedFusionReg(nn.Module):
    """Token-wise gated fusion with optional weak relative-branch dropout."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        gate_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_residual_concat: bool = True,
        rel_branch_dropout_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_residual_concat = bool(use_residual_concat)

        rd = dict(rel_branch_dropout_cfg or {})
        self.rel_drop_enabled = bool(rd.get("enabled", False))
        self.rel_drop_p = float(rd.get("p", 0.05))
        self.rel_drop_mode = str(rd.get("mode", "zero")).lower().strip()
        self.rel_drop_scale = float(rd.get("scale_factor", 0.5))
        if self.rel_drop_mode not in {"zero", "scale"}:
            raise ValueError(f"Unsupported rel_branch_dropout.mode: {self.rel_drop_mode}")

        self.abs_proj = nn.Linear(hidden_dim, hidden_dim)
        self.contour_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rel_proj = nn.Linear(hidden_dim, hidden_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden_dim, 3),
        )

        self.concat_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_abs: torch.Tensor,
        h_contour: torch.Tensor,
        h_rel: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        p_abs = self.abs_proj(h_abs)
        p_contour = self.contour_proj(h_contour)
        p_rel = self.rel_proj(h_rel)

        p_rel, drop_ratio = _apply_relative_branch_dropout(
            p_rel,
            enabled=self.rel_drop_enabled,
            p=self.rel_drop_p,
            mode=self.rel_drop_mode,
            scale_factor=self.rel_drop_scale,
            training=self.training,
            token_mask=token_mask,
        )

        cat = torch.cat([p_abs, p_contour, p_rel], dim=-1)
        gate_logits = self.gate_mlp(cat)
        gate_weights = torch.softmax(gate_logits, dim=-1)

        fused = (
            gate_weights[..., 0:1] * p_abs
            + gate_weights[..., 1:2] * p_contour
            + gate_weights[..., 2:3] * p_rel
        )

        if self.use_residual_concat:
            fused = fused + self.concat_proj(cat)

        fused = self.norm(fused)

        aux = {
            "rel_dropout_applied_ratio": drop_ratio,
        }
        return fused, gate_weights, aux