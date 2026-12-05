"""Classifying images with a fine-tuned model, and the ``peftkit predict`` command."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Annotated, Any

import torch
import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from peftkit.data import is_image_file, load_image
from peftkit.model import get_device, load_finetuned
from peftkit.transforms import eval_transform

console = Console()


class Predictor:
    """Load a fine-tuned model once, then classify images (PIL images or file paths)."""

    def __init__(
        self,
        model_dir: str | os.PathLike,
        device: torch.device | None = None,
        base_model_factory: Callable[[int], Any] | None = None,
    ):
        self.device = device or get_device()
        self.model, self.metadata = load_finetuned(model_dir, self.device, base_model_factory)
        self.class_names: list[str] = self.metadata["class_names"]

    @torch.no_grad()
    def predict(
        self, images: Sequence[str | os.PathLike | Image.Image], top_k: int = 1, batch_size: int = 32
    ) -> list[list[dict[str, Any]]]:
        """Return, for each image, its top_k predictions: [{"label": str, "confidence": float}, ...]."""
        top_k = min(top_k, len(self.class_names))
        results = []
        for start in range(0, len(images), batch_size):
            batch = [
                load_image(i) if isinstance(i, (str, os.PathLike)) else i.convert("RGB")
                for i in images[start : start + batch_size]
            ]
            pixels = torch.stack([eval_transform(img) for img in batch]).to(self.device)
            probs = self.model(pixel_values=pixels).logits.softmax(dim=1)
            conf, idx = probs.topk(top_k, dim=1)
            for c_row, i_row in zip(conf.tolist(), idx.tolist(), strict=True):
                results.append(
                    [{"label": self.class_names[i], "confidence": c} for c, i in zip(c_row, i_row, strict=True)]
                )
        return results


def collect_images(paths: Iterable[str | os.PathLike]) -> list[str]:
    """Expand folders into the image files they contain (recursively, sorted)."""
    files = []
    for p in map(str, paths):
        if os.path.isdir(p):
            for root, _, names in sorted(os.walk(p)):
                files.extend(os.path.join(root, n) for n in sorted(names) if is_image_file(n))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def predict(
    images: Annotated[list[Path], typer.Argument(help="Image files and/or folders of images to classify.")],
    model_dir: Annotated[Path, typer.Option(help="Folder saved by 'peftkit train'.")] = Path("peftkit_model"),
    top_k: Annotated[int, typer.Option(min=1, help="How many of the most likely classes to show per image.")] = 1,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
) -> None:
    """Classify images with a fine-tuned model."""
    files = collect_images(images)
    if not files:
        raise typer.BadParameter("No image files found.")

    predictor = Predictor(model_dir)
    predictions = predictor.predict(files, top_k=top_k)

    if as_json:
        # Plain print, not rich: JSON output must not be reformatted or highlighted.
        print(json.dumps([{"image": f, "predictions": p} for f, p in zip(files, predictions, strict=True)], indent=2))
        return

    table = Table()
    table.add_column("Image", overflow="fold")  # wrap long paths rather than hiding the filename
    table.add_column("Prediction")
    table.add_column("Confidence", justify="right")
    for f, preds in zip(files, predictions, strict=True):
        for rank, p in enumerate(preds):
            table.add_row(f if rank == 0 else "", p["label"], f"{p['confidence']:.1%}")
    console.print(table)
