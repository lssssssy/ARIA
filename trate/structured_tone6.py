from __future__ import annotations

import torch


# tone index order: 0..5 => tone1..tone6
# contour index: 0 level, 1 rising, 2 departing
# register index: 0 yin, 1 yang


def build_structured_tone6_logits(register_logits: torch.Tensor, contour_logits: torch.Tensor) -> torch.Tensor:
    """Compose 6-way tone logits from register(2) + contour(3) logits.

    tone1 = yin + level
    tone2 = yin + rising
    tone3 = yin + departing
    tone4 = yang + level
    tone5 = yang + rising
    tone6 = yang + departing
    """
    yin = register_logits[..., 0:1]
    yang = register_logits[..., 1:2]

    lvl = contour_logits[..., 0:1]
    ris = contour_logits[..., 1:2]
    dep = contour_logits[..., 2:3]

    return torch.cat(
        [
            yin + lvl,
            yin + ris,
            yin + dep,
            yang + lvl,
            yang + ris,
            yang + dep,
        ],
        dim=-1,
    )


def structured_tone6_probs(register_logits: torch.Tensor, contour_logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(build_structured_tone6_logits(register_logits, contour_logits), dim=-1)


def tone6_to_height_matrix(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Map tone1..tone6 to height classes [Low, Mid, Mid-High, High]."""
    m = torch.zeros((6, 4), dtype=dtype, device=device)
    # tone1,2 -> High
    m[0, 3] = 1.0
    m[1, 3] = 1.0
    # tone3,5 -> Mid-High
    m[2, 2] = 1.0
    m[4, 2] = 1.0
    # tone4 -> Low
    m[3, 0] = 1.0
    # tone6 -> Mid
    m[5, 1] = 1.0
    return m


def derived_height_from_structured(register_logits: torch.Tensor, contour_logits: torch.Tensor) -> torch.Tensor:
    p_tone = structured_tone6_probs(register_logits, contour_logits)
    m = tone6_to_height_matrix(register_logits.device, register_logits.dtype)
    return torch.matmul(p_tone, m)
