"""Shared test constants and builders (fixtures live in conftest.py)."""

import numpy as np
import torch
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification

CLASSES = ("cat", "dog")
IMAGES_PER_CLASS = 8
NUM_LAYERS = 2


def make_tiny_vit(num_labels):
    """A ViT with vit-base's module names and 224px input, but tiny sizes, so tests run in seconds
    without downloading weights. Initialised from a fixed seed so every call returns the same weights,
    like the pretrained base model does (adapter-only checkpoints rely on that)."""
    config = ViTConfig(
        hidden_size=32,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=224,
        patch_size=32,
        num_labels=num_labels,
    )
    with torch.random.fork_rng():
        torch.manual_seed(1234)
        return ViTForImageClassification(config)


def write_images(folder, n, size=32):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"{i}.jpg")
