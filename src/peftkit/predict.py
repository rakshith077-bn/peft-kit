import json
import logging
import os

import torch
import typer
from rich.console import Console
from rich.table import Table
from typing_extensions import Annotated

from peftkit.load_dataset import is_image_file, load_image
from peftkit.model import get_device, load_finetuned
from peftkit.utilities import transformations

console = Console()


class Predictor:
    """Load a fine-tuned model once, then classify images (PIL images or file paths)."""

    def __init__(self, model_dir, device=None, base_model_factory=None):
        self.device = device or get_device()
        self.model, self.metadata = load_finetuned(model_dir, self.device, base_model_factory)
        self.class_names = self.metadata["class_names"]

    @torch.no_grad()
    def predict(self, images, top_k=1, batch_size=32):
        """Return, for each image, its top_k predictions: [{"label": str, "confidence": float}, ...]."""
        top_k = min(top_k, len(self.class_names))
        results = []
        for start in range(0, len(images), batch_size):
            batch = [load_image(i) if isinstance(i, (str, os.PathLike)) else i.convert("RGB")
                     for i in images[start:start + batch_size]]
            pixels = torch.stack([transformations(img) for img in batch]).to(self.device)
            probs = self.model(pixel_values=pixels).logits.softmax(dim=1)
            conf, idx = probs.topk(top_k, dim=1)
            for c_row, i_row in zip(conf.tolist(), idx.tolist()):
                results.append([{"label": self.class_names[i], "confidence": c} for c, i in zip(c_row, i_row)])
        return results


def collect_images(paths):
    """Expand folders into the image files they contain (recursively, sorted)."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in sorted(os.walk(p)):
                files.extend(os.path.join(root, n) for n in sorted(names) if is_image_file(n))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def main(
    images: Annotated[list[str], typer.Argument(help="Image files and/or folders of images to classify.")],
    model_dir: Annotated[str, typer.Option(help="Folder saved by peftkit-train.")] = "peftkit_model",
    top_k: Annotated[int, typer.Option(help="How many of the most likely classes to show per image.")] = 1,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
):
    logging.getLogger("transformers").setLevel(logging.ERROR)
    files = collect_images(images)
    if not files:
        raise typer.BadParameter("No image files found.")

    predictor = Predictor(model_dir)
    predictions = predictor.predict(files, top_k=top_k)

    if as_json:
        print(json.dumps([{"image": f, "predictions": p} for f, p in zip(files, predictions)], indent=2))
        return

    table = Table()
    table.add_column("Image", overflow="fold")  # wrap long paths rather than hiding the filename
    table.add_column("Prediction")
    table.add_column("Confidence", justify="right")
    for f, preds in zip(files, predictions):
        for rank, p in enumerate(preds):
            table.add_row(f if rank == 0 else "", p["label"], f"{p['confidence']:.1%}")
    console.print(table)


app = typer.Typer()
app.command()(main)

if __name__ == "__main__":
    app()
