"""Building, saving and loading LoRA-adapted ViT classifiers."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from typing import Any

import peft
import torch
import torch.nn as nn
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import ViTForImageClassification

BASE_MODEL_NAME = "google/vit-base-patch16-224"
METADATA_FILE = "peftkit.json"
CLASSIFIER_MODULE = "classifier"

# Attention query/value projection names used by Hugging Face vision models, most specific first. Adapting query and
# value is the setup from the original LoRA paper: most of the benefit for a fraction of the parameters. Names are
# matched by suffix, so one entry covers every layer. transformers 5 uses q_proj/v_proj for ViT; older releases and
# some architectures use query/value.
QUERY_VALUE_NAMES = (("q_proj", "v_proj"), ("query", "value"))
# Fused query/key/value projections (one Linear layer computing all three).
FUSED_QKV_NAMES = ("qkv",)
# PEFT's own fallback: every Linear layer except the output head.
ALL_LINEAR = "all-linear"


def get_device() -> torch.device:
    """CUDA if available, then Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_target_modules(model: nn.Module) -> list[str] | str:
    """Choose which layers LoRA adapts, from the model's own module names.

    Returns the attention query and value projections when the model has them, a fused qkv projection
    otherwise, and PEFT's ``"all-linear"`` for architectures with neither (e.g. convolutional backbones).
    """
    linear_names = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[0] != CLASSIFIER_MODULE
    }
    for query, value in QUERY_VALUE_NAMES:
        if query in linear_names and value in linear_names:
            return [query, value]
    fused = [name for name in FUSED_QKV_NAMES if name in linear_names]
    return fused or ALL_LINEAR


def lora_config(r: int = 8, target_modules: Sequence[str] | str = ("q_proj", "v_proj")) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.1,
        target_modules=target_modules if isinstance(target_modules, str) else list(target_modules),
        # The classifier head is replaced to match the dataset's classes, so it must be trained too.
        modules_to_save=[CLASSIFIER_MODULE],
        inference_mode=False,
    )


def load_base_model(num_labels: int, model_name: str = BASE_MODEL_NAME) -> ViTForImageClassification:
    # float32: float16 weights are unstable for training and unsupported for many CPU ops.
    return ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,  # replace the 1000-class ImageNet head
        torch_dtype=torch.float32,
    )


def _set_label_names(model: ViTForImageClassification, class_names: Sequence[str] | None) -> None:
    if class_names:
        model.config.id2label = dict(enumerate(class_names))
        model.config.label2id = {name: i for i, name in enumerate(class_names)}


def prepare_model(
    device: torch.device,
    num_labels: int,
    base_model: ViTForImageClassification | None = None,
    r: int = 8,
    class_names: Sequence[str] | None = None,
    target_modules: Sequence[str] | str | None = None,
) -> PeftModel:
    """Wrap a ViT classifier with LoRA adapters. Pass base_model to skip downloading the pretrained ViT.

    target_modules names the layers to adapt (matched by name suffix). By default they are detected from the
    model with :func:`detect_target_modules`.
    """
    if base_model is None:
        base_model = load_base_model(num_labels)
    _set_label_names(base_model, class_names)
    if target_modules is None:
        target_modules = detect_target_modules(base_model)
    elif not isinstance(target_modules, str) and not target_modules:
        raise ValueError("target_modules must name at least one layer.")
    model = get_peft_model(base_model, lora_config(r, target_modules))
    return model.to(device)


def save_finetuned(
    model: PeftModel,
    output_dir: str | os.PathLike,
    class_names: Sequence[str],
    base_model_name: str = BASE_MODEL_NAME,
    **extra_metadata: Any,
) -> None:
    """Save only the trained weights (LoRA adapters and classifier head, about 1 MB) plus the metadata
    needed to rebuild the model: class names, base model and anything in extra_metadata."""
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    metadata = {
        "class_names": list(class_names),
        "base_model": base_model_name,
        # Layer names, and so the saved adapter's keys, can change between library versions.
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        **extra_metadata,
    }
    with open(os.path.join(output_dir, METADATA_FILE), "w") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(model_dir: str | os.PathLike) -> dict[str, Any]:
    path = os.path.join(model_dir, METADATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; is {str(model_dir)!r} a folder saved by 'peftkit train'?")
    with open(path) as f:
        return json.load(f)


def load_finetuned(
    model_dir: str | os.PathLike,
    device: torch.device,
    base_model_factory: Callable[[int], ViTForImageClassification] | None = None,
) -> tuple[PeftModel, dict[str, Any]]:
    """Rebuild a model saved by save_finetuned. Returns (model, metadata), model in eval mode.

    base_model_factory(num_labels) can supply the base ViT (used by tests to avoid downloads).
    """
    metadata = load_metadata(model_dir)
    class_names = metadata["class_names"]
    if base_model_factory is not None:
        base_model = base_model_factory(len(class_names))
    else:
        base_model = load_base_model(len(class_names), metadata.get("base_model", BASE_MODEL_NAME))
    _set_label_names(base_model, class_names)
    try:
        model = PeftModel.from_pretrained(base_model, model_dir).to(device)
    except ValueError as e:
        if "No modules were targeted" not in str(e):
            raise
        saved = metadata.get("library_versions", {}).get("transformers", "unknown (PeftKit 0.3 or earlier)")
        raise ValueError(
            f"The model in {str(model_dir)!r} adapts layers that the installed transformers "
            f"{transformers.__version__} doesn't have (it was saved with transformers {saved}). transformers 5.9 "
            "renamed the attention layers of ViT and related models. Load it with the transformers version it was "
            "saved with, or train it again."
        ) from e
    model.eval()
    return model, metadata
