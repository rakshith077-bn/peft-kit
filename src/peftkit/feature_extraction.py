import logging

import pandas as pd
import torch
import typer
from rich import print
from torch.utils.data import DataLoader
from typing_extensions import Annotated

from peftkit.load_dataset import ImageDataset
from peftkit.model import get_device, load_finetuned
from peftkit.utilities import transformations


def extract_features(model, dataset, device, batch_size=32):
    """Run the model over the dataset. Returns a DataFrame of output features plus a 'label' column."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features, labels = [], []

    with torch.no_grad():
        for images, batch_labels in loader:
            outputs = model(pixel_values=images.to(device)).logits
            features.extend(outputs.cpu().tolist())
            labels.extend(batch_labels.tolist())

    df = pd.DataFrame(features)
    df["label"] = labels
    return df


def main(
    data_path: Annotated[str, typer.Option(help="Dataset folder with one sub-folder of images per class.")],
    model_dir: Annotated[str, typer.Option(help="Folder saved by peftkit-train.")] = "peftkit_model",
    output: Annotated[str, typer.Option(help="Where to write the features CSV.")] = "embeddings.csv",
):
    logging.getLogger("transformers").setLevel(logging.ERROR)
    device = get_device()
    model, _ = load_finetuned(model_dir, device)
    dataset = ImageDataset(root_dir=data_path, transform=transformations)
    extract_features(model, dataset, device).to_csv(output, index=False)
    print(f"Saved features for {len(dataset)} images to {output}")


app = typer.Typer()
app.command()(main)

if __name__ == '__main__':
    app()
