"""Exporting per-class model scores to CSV, and the ``peftkit extract`` command."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import pandas as pd
import torch
import torch.nn as nn
import typer
from rich.console import Console
from torch.utils.data import DataLoader

from peftkit.data import ImageDataset
from peftkit.model import get_device, load_finetuned
from peftkit.transforms import eval_transform

console = Console()


def extract_scores(
    model: nn.Module,
    dataset: ImageDataset,
    device: torch.device,
    class_names: Sequence[str] | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Run the model over the dataset.

    Returns one row per image: the model's raw score (logit) for each class, named after
    class_names if given, plus a 'label' column holding the image's folder name.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scores, labels = [], []

    model.eval()
    with torch.no_grad():
        for images, batch_labels in loader:
            scores.extend(model(pixel_values=images.to(device)).logits.cpu().tolist())
            labels.extend(dataset.classes[i] for i in batch_labels.tolist())

    df = pd.DataFrame(scores, columns=list(class_names) if class_names else None)
    df["label"] = labels
    return df


def extract(
    data_path: Annotated[Path, typer.Option(help="Dataset folder with one sub-folder of images per class.")],
    model_dir: Annotated[Path, typer.Option(help="Folder saved by 'peftkit train'.")] = Path("peftkit_model"),
    output: Annotated[Path, typer.Option(help="Where to write the scores CSV.")] = Path("scores.csv"),
) -> None:
    """Write the model's per-class scores for every image in a dataset to CSV."""
    device = get_device()
    model, metadata = load_finetuned(model_dir, device)
    dataset = ImageDataset(root_dir=data_path, transform=eval_transform)
    extract_scores(model, dataset, device, class_names=metadata["class_names"]).to_csv(output, index=False)
    console.print(f"Saved scores for {len(dataset)} images to {output}")
