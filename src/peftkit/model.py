import json
import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import ViTForImageClassification

BASE_MODEL_NAME = "google/vit-base-patch16-224"
# Matched by suffix, so this adapts the query and value projections in every encoder layer.
TARGET_MODULES = ["query", "value"]
METADATA_FILE = "peftkit.json"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lora_config(r=8):
    return LoraConfig(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.1,
        target_modules=TARGET_MODULES,
        # The classifier head is replaced to match the dataset's classes, so it must be trained too.
        modules_to_save=["classifier"],
        inference_mode=False,
    )


def load_base_model(num_labels, model_name=BASE_MODEL_NAME):
    # float32: float16 weights are unstable for training and unsupported for many CPU ops.
    return ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,  # replace the 1000-class ImageNet head
        torch_dtype=torch.float32,
    )


def _set_label_names(model, class_names):
    if class_names:
        model.config.id2label = dict(enumerate(class_names))
        model.config.label2id = {name: i for i, name in enumerate(class_names)}


def prepare_model(device, num_labels, base_model=None, r=8, class_names=None):
    """Wrap a ViT classifier with LoRA adapters. Pass base_model to skip downloading the pretrained ViT."""
    if base_model is None:
        base_model = load_base_model(num_labels)
    _set_label_names(base_model, class_names)
    model = get_peft_model(base_model, lora_config(r))
    return model.to(device)


def save_finetuned(model, output_dir, class_names, base_model_name=BASE_MODEL_NAME, **extra_metadata):
    """Save only the trained weights (LoRA adapters + classifier head, a few MB) plus the metadata
    needed to rebuild the model: class names, base model and anything in extra_metadata."""
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    metadata = {"class_names": list(class_names), "base_model": base_model_name, **extra_metadata}
    with open(os.path.join(output_dir, METADATA_FILE), "w") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(model_dir):
    path = os.path.join(model_dir, METADATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; is {model_dir!r} a folder saved by peftkit-train?")
    with open(path) as f:
        return json.load(f)


def load_finetuned(model_dir, device, base_model_factory=None):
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
