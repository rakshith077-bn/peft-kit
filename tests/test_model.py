import json
import os

import pytest
import torch
from safetensors.torch import load_file

from peftkit.model import ALL_LINEAR, detect_target_modules, get_device, load_finetuned, load_metadata, prepare_model
from tests.helpers import CLASSES, NUM_LAYERS, make_tiny_vit


def test_get_device_returns_available_device():
    assert get_device().type in {"cpu", "cuda", "mps"}


def _adapted_layers(model):
    """Names of the modules that received LoRA weights."""
    return {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A." in n}


def test_lora_adapts_query_and_value_in_every_layer(device):
    model = prepare_model(device, num_labels=2)
    adapted = _adapted_layers(model)
    assert len(adapted) == 2 * NUM_LAYERS
    suffixes = {name.rsplit(".", 1)[-1] for name in adapted}
    assert suffixes == set(detect_target_modules(make_tiny_vit(2)))
    assert not any(s.startswith("k") for s in suffixes)  # keys are not adapted


class _Block(torch.nn.Module):
    def __init__(self, *names):
        super().__init__()
        for name in names:
            setattr(self, name, torch.nn.Linear(4, 4))


class _Model(torch.nn.Module):
    def __init__(self, *names):
        super().__init__()
        self.encoder = torch.nn.ModuleList([_Block(*names), _Block(*names)])
        self.classifier = torch.nn.Linear(4, 2)


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (("q_proj", "k_proj", "v_proj", "o_proj"), ["q_proj", "v_proj"]),  # transformers 5 ViT, DeiT, ...
        (("query", "key", "value", "dense"), ["query", "value"]),  # older naming, e.g. Swin, DINOv2
        (("qkv", "proj"), ["qkv"]),  # fused projections
        (("pwconv1", "pwconv2"), ALL_LINEAR),  # no attention, e.g. ConvNeXt
    ],
)
def test_detect_target_modules(names, expected):
    assert detect_target_modules(_Model(*names)) == expected


def test_classifier_is_never_a_target():
    model = _Model("fc")
    model.classifier = torch.nn.Linear(4, 2)
    model.encoder[0].q_proj = torch.nn.Linear(4, 4)  # q without v: no query/value pair
    assert detect_target_modules(model) == ALL_LINEAR


def test_target_modules_can_be_overridden(device):
    # Adapt the key projection instead of query/value. Its name depends on the transformers version.
    key = "k_proj" if detect_target_modules(make_tiny_vit(2)) == ["q_proj", "v_proj"] else "key"
    model = prepare_model(device, num_labels=2, target_modules=[key])
    suffixes = {name.rsplit(".", 1)[-1] for name in _adapted_layers(model)}
    assert suffixes == {key}


def test_unknown_target_modules_raise(device):
    with pytest.raises(ValueError):
        prepare_model(device, num_labels=2, target_modules=["no_such_layer"])
    with pytest.raises(ValueError, match="at least one"):
        prepare_model(device, num_labels=2, target_modules=[])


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
    with pytest.raises(FileNotFoundError, match="peftkit train"):
        load_metadata(str(tmp_path))


def test_metadata_records_library_versions(saved_model):
    meta = json.loads((saved_model[0] / "peftkit.json").read_text())
    assert set(meta["library_versions"]) == {"torch", "transformers", "peft"}


def test_loading_with_mismatched_layer_names_explains_why(saved_model, device):
    # Simulate a model saved with a transformers version whose layer names differ from the installed one.
    out = saved_model[0]
    config = json.loads((out / "adapter_config.json").read_text())
    config["target_modules"] = ["layer_name_from_another_version"]
    (out / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="saved with transformers"):
        load_finetuned(str(out), device, base_model_factory=make_tiny_vit)
