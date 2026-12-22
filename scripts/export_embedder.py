"""Save the frozen MobileNetV3-Large embedder state dict for offline runtime."""

from __future__ import annotations

import torch
from torchvision import models

from pawfund.paths import MODELS


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    net.classifier[-1] = torch.nn.Identity()
    path = MODELS / "mobilenet_v3_large_embedder.pt"
    torch.save(net.state_dict(), path)
    print("saved", path, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
