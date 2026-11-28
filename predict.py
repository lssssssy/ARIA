"""Predict one line of 0243 labels from the original TRATE test feature format."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from trate.model import HTRCV3GFSeed3Model


MODEL_DIR = Path(__file__).resolve().parent / "models"
LEVEL_TO_0243 = (0, 2, 4, 3)


def feature_batch(features, config):
    absolute_keys = config["abs_feature_keys"]
    relative_keys = config["rel_feature_keys"]
    widths = {
        "absolute": len(absolute_keys),
        "relative": len(relative_keys),
        "contour_log_f0": config["contour_length"],
        "contour_voiced_mask": config["contour_length"],
    }
    matrices = {}
    for key, width in widths.items():
        matrix = torch.tensor(features[key], dtype=torch.float32)
        if matrix.ndim != 2 or matrix.size(1) != width or not torch.isfinite(matrix).all():
            raise ValueError(f"{key} must be a finite numeric matrix with {width} columns")
        matrices[key] = matrix.unsqueeze(0)
    absolute = matrices["absolute"]
    relative = matrices["relative"]
    length = absolute.size(1)
    if not 1 <= length <= config["model"]["max_position"]:
        raise ValueError("Line length exceeds the supported range")
    if any(matrix.size(1) != length for matrix in matrices.values()):
        raise ValueError("All four matrices must have one row per character")
    pairs = [(i, i + offset) for offset in config["pair_offsets"] for i in range(length - offset)]
    return {
        "abs_features": absolute,
        "rel_features": relative,
        "contour_features": matrices["contour_log_f0"],
        "contour_voiced_mask": matrices["contour_voiced_mask"],
        "mask": torch.ones(1, length, dtype=torch.bool),
        "bias_median": absolute[..., absolute_keys.index("median_log_f0")],
        "bias_rank": relative[..., relative_keys.index("percent_rank_median")],
        "bias_pos": relative[..., relative_keys.index("normalized_position")],
        "pair_index": torch.tensor(pairs, dtype=torch.long).reshape(1, len(pairs), 2),
    }


@torch.inference_mode()
def predict(features):
    config = json.loads((MODEL_DIR / "trate.json").read_text(encoding="utf-8"))
    batch = feature_batch(features, config)
    model = HTRCV3GFSeed3Model(
        len(config["abs_feature_keys"]), len(config["rel_feature_keys"]), **config["model"]
    )
    model.load_state_dict(load_file(str(MODEL_DIR / "trate-seed3407.safetensors")), strict=True)
    model.eval()
    levels = model.decode_height(model(**batch)["height_logits"], batch["mask"])[0]
    return [LEVEL_TO_0243[level - 1] for level in levels]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="One line of aligned acoustic features (JSON)")
    args = parser.parse_args()
    features = json.loads(args.features.read_text(encoding="utf-8"))
    print(json.dumps({"predicted_0243": predict(features)}))
