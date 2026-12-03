"""Calibrate a similarity screen using the frontal train and validation embeddings."""

import numpy as np
import torch
from torch.nn import functional as F

from .vision import OUTPUT, WEIGHTS_SHA256, reference_distance


def load_features(split):
    with np.load(OUTPUT / f"{split}_features.npz", allow_pickle=False) as cache:
        return torch.from_numpy(cache["features"])


def main():
    references = F.normalize(load_features("train"))
    validation = reference_distance(load_features("val"), references)
    cutoff = float(torch.quantile(validation, 0.95))
    path = OUTPUT / "input_gate.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"encoder_sha256": WEIGHTS_SHA256, "references": references,
                "max_distance": cutoff}, temporary)
    temporary.replace(path)
    test = reference_distance(load_features("test"), references)
    print(f"Distance cutoff: {cutoff:.5f}; held-out frontal images passed: "
          f"{int((test <= cutoff).sum())}/{len(test)}")


if __name__ == "__main__":
    main()
