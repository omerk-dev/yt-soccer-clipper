"""OSNet-AIN appearance embedder (vendored model + downloaded re-ID weights).

Domain-generalizable OSNet (adaptive instance norm) is well-suited to our
out-of-distribution amateur footage. Pure-torch, runs on MPS/CUDA/CPU.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models", "osnet_ain_x1_0_msmt17.pth")
# torchreid model-zoo Drive id for the domain-generalizable osnet_ain_x1_0.
_WEIGHTS_GDRIVE_ID = "1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal"


def _ensure_weights(path):
    """Download the OSNet weights on first use (they're gitignored)."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"OSNet weights not found, downloading to {path} ...")
    import gdown
    gdown.download(id=_WEIGHTS_GDRIVE_ID, output=path, quiet=False)
    return path


def build_embedder(device, weights=DEFAULT_WEIGHTS):
    import torch
    from osnet_ain import osnet_ain_x1_0

    weights = _ensure_weights(weights)

    model = osnet_ain_x1_0(num_classes=1000, pretrained=False, loss="softmax")
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    # drop the classifier head (trained for a different #IDs); we only want features
    sd = {k.replace("module.", ""): v for k, v in sd.items()
          if not k.replace("module.", "").startswith("classifier.")}
    model.load_state_dict(sd, strict=False)
    model.eval().to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(crops_bgr, batch=128):
        feats = []
        for i in range(0, len(crops_bgr), batch):
            chunk = crops_bgr[i:i + batch]
            arr = np.stack([
                cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (128, 256))
                for c in chunk
            ])
            t = torch.from_numpy(arr).to(device).float().permute(0, 3, 1, 2) / 255.0
            t = (t - mean) / std
            f = model(t)
            f = torch.nn.functional.normalize(f, dim=1)
            feats.append(f.cpu().numpy())
        return np.concatenate(feats, axis=0)

    return embed
