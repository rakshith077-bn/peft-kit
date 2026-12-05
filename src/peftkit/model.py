"""Building, saving and loading LoRA-adapted ViT classifiers."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import ViTForImageClassification

BASE_MODEL_NAME = "google/vit-base-patch16-224"
# Matched by suffix, so this adapts the query and value projections in every encoder layer
# (vit.encoder.layer.<i>.attention.attention.{query,value}). Adapting query and value is the
# setup from the original LoRA paper and gives most of the benefit for a fraction of the parameters.
TARGET_MODULES = ["query", "value"]
METADATA_FILE = "peftkit.json"


def get_device() -> torch.device:
    """CUDA if available, then Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lora_config(r: int = 8) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.1,
        target_modules=TARGET_MODULES,
        # The classifier head is replaced to match the dataset's classes, so it must be trained too.
        modules_to_save=["classifier"],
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
) -> PeftModel:
    """Wrap a ViT classifier with LoRA adapters. Pass base_model to skip downloading the pretrained ViT."""
    if base_model is None:
        base_model = load_base_model(num_labels)
    _set_label_names(base_model, class_names)
    model = get_peft_model(base_model, lora_config(r))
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
    metadata = {"class_names": list(class_names), "base_model": base_model_name, **extra_metadata}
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
    model = PeftModel.from_pretrained(base_model, model_dir).to(device)
    model.eval()
    return model, metadata
