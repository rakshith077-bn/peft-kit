import json
import os

import pytest
import torch

from peftkit.model import load_finetuned, load_metadata, prepare_model
from tests.conftest import CLASSES, NUM_LAYERS, make_tiny_vit


def test_get_device_returns_available_device():
    from peftkit.model import get_device
    assert get_device().type in {"cpu", "cuda", "mps"}


def test_lora_adapts_query_and_value_in_every_layer(device):
    model = prepare_model(device, num_labels=2)
    names = [n for n, _ in model.named_parameters()]
    for layer in range(NUM_LAYERS):
        for proj in ("query", "value"):
            assert any(f"layer.{layer}.attention.attention.{proj}.lora_A" in n for n in names), (layer, proj)
    assert not any("key.lora_A" in n for n in names)


def test_only_lora_and_classifier_are_trainable(device):
    model = prepare_model(device, num_labels=3)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable
    for name in trainable:
        assert "lora_" in name or "classifier" in name, name


def test_lora_rank_is_configurable(device):
    model = prepare_model(device, num_labels=2, r=4)
    a = next(p for n, p in model.named_parameters() if "lora_A" in n)
    assert a.shape[0] == 4


def test_output_has_one_logit_per_class(device):
    model = prepare_model(device, num_labels=3)
    model.eval()
    with torch.no_grad():
        assert model(pixel_values=torch.randn(2, 3, 224, 224)).logits.shape == (2, 3)


def test_class_names_stored_in_config(device):
    model = prepare_model(device, num_labels=2, class_names=["cat", "dog"])
    assert model.config.id2label == {0: "cat", 1: "dog"}


def test_model_is_float32_on_requested_device(device):
    p = next(prepare_model(device, num_labels=2).parameters())
    assert p.dtype == torch.float32 and p.device.type == device.type


def test_save_writes_only_adapter_and_metadata(saved_model):
    out, _ = saved_model
    files = set(os.listdir(out))
    assert {"adapter_model.safetensors", "adapter_config.json", "peftkit.json"} <= files
    meta = json.loads((out / "peftkit.json").read_text())
    assert meta["class_names"] == list(CLASSES)
    assert meta["base_model"] == "tiny"
    assert meta["note"] == "test"


def test_saved_adapter_excludes_frozen_base_weights(saved_model):
    from safetensors.torch import load_file
    keys = load_file(str(saved_model[0] / "adapter_model.safetensors")).keys()
    assert keys
    assert all("lora_" in k or "classifier" in k for k in keys), keys


def test_load_finetuned_reproduces_outputs(saved_model, device):
    out, original = saved_model
    loaded, meta = load_finetuned(str(out), device, base_model_factory=make_tiny_vit)
    assert not loaded.training
    assert meta["class_names"] == list(CLASSES)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(original(pixel_values=x).logits, loaded(pixel_values=x).logits, atol=1e-6)


def test_load_finetuned_uses_default_loader(saved_model, device):
    # The autouse fixture patches load_base_model, so the no-factory path works offline too.
    loaded, _ = load_finetuned(str(saved_model[0]), device)
    assert loaded.config.id2label == {0: "cat", 1: "dog"}


def test_missing_metadata_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="peftkit-train"):
        load_metadata(str(tmp_path))
