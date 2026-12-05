import numpy as np
import pytest
import torch
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification

import peftkit.model as model_module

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


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Replace the pretrained ViT with the tiny one everywhere, so no test hits the network."""
    monkeypatch.setattr(model_module, "load_base_model", lambda num_labels, *a, **k: make_tiny_vit(num_labels))


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def device():
    return torch.device("cpu")


def write_images(folder, n, size=32):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"{i}.jpg")


@pytest.fixture
def tiny_dataset(tmp_path):
    """root/cat/*.jpg and root/dog/*.jpg, 8 random 32x32 images each."""
    root = tmp_path / "data"
    for cls in CLASSES:
        write_images(root / cls, IMAGES_PER_CLASS)
    return root


@pytest.fixture
def saved_model(tmp_path, device):
    """A tiny model with non-zero LoRA weights, saved with save_finetuned. Returns (dir, model)."""
    model = model_module.prepare_model(device, num_labels=len(CLASSES), class_names=list(CLASSES))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_()  # LoRA B starts at zero; make it non-zero so loading is actually tested
    model.eval()
    out = tmp_path / "model"
    model_module.save_finetuned(model, str(out), list(CLASSES), base_model_name="tiny", note="test")
    return out, model
