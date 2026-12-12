import numpy as np
import pytest
import torch

import peftkit.model as model_module
from tests.helpers import CLASSES, IMAGES_PER_CLASS, make_tiny_vit, write_images


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch, request):
    """Replace the pretrained ViT with the tiny one everywhere, so no test hits the network.
    End-to-end tests (marked ``e2e``) use the real pretrained model instead."""
    if request.node.get_closest_marker("e2e"):
        return
    monkeypatch.setattr(model_module, "load_base_model", lambda num_labels, *a, **k: make_tiny_vit(num_labels))


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def device():
    return torch.device("cpu")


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
