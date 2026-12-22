"""Frozen MobileNetV3-Large image encoder used by modelling and the demo app."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from .image_features import STAT_NAMES, compute_image_stats
from .paths import MODELS


TORCH_MEAN = [0.485, 0.456, 0.406]
TORCH_STD = [0.229, 0.224, 0.225]
EMBEDDING_DIM = 1280


class EmbeddingExtractor:
    def __init__(self, device: str | None = None):
        self.device = torch.device(device or "cpu")
        local_weights = MODELS / "mobilenet_v3_large_embedder.pt"
        if local_weights.exists():
            # Offline-friendly: the frozen ImageNet classifier head is not
            # needed; only the 1280-d pooled embedding is used.
            net = models.mobilenet_v3_large(weights=None)
            net.classifier[-1] = torch.nn.Identity()
            net.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
        else:
            net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
            net.classifier[-1] = torch.nn.Identity()
        self.net = net.to(self.device).eval()
        self.tf = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(TORCH_MEAN, TORCH_STD),
            ]
        )

    @staticmethod
    def image_stats(im: Image.Image) -> np.ndarray:
        stats = compute_image_stats(im)
        return np.asarray([stats[k] for k in STAT_NAMES], dtype=np.float32)

    @torch.inference_mode()
    def embed_pil(self, im: Image.Image) -> np.ndarray:
        im = im.convert("RGB")
        x = self.tf(im).unsqueeze(0).to(self.device)
        z = self.net(x).squeeze(0).cpu().numpy().astype(np.float32)
        return z

    @torch.inference_mode()
    def embed_pil_with_stats(self, im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        im = im.convert("RGB")
        return self.embed_pil(im), self.image_stats(im)
