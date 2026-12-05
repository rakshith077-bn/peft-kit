"""Image-folder datasets and stratified train/validation/test splitting."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset

from peftkit.transforms import eval_transform, train_transform

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def is_image_file(name: str | os.PathLike) -> bool:
    """True for files with an image extension, skipping hidden files such as .DS_Store."""
    base = os.path.basename(name)
    return not base.startswith(".") and os.path.splitext(base)[1].lower() in IMAGE_EXTENSIONS


def load_image(path: str | os.PathLike) -> Image.Image:
    """Open an image as RGB, applying the camera's EXIF rotation so phone photos aren't sideways."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


class ImageDataset(Dataset):
    """Images laid out as ``root_dir/<class_name>/<image>``.

    Class labels follow sorted folder order and images are listed in sorted order, so two
    instances over the same folder line up index for index.
    """

    def __init__(self, root_dir: str | os.PathLike, transform: Callable | None = None):
        self.root_dir = root_dir
        self.transform = transform if transform is not None else eval_transform
        self.image_paths: list[str] = []
        self.labels: list[int] = []
        self.classes = sorted(
            folder
            for folder in os.listdir(root_dir)
            if not folder.startswith(".") and os.path.isdir(os.path.join(root_dir, folder))
        )

        for label_idx, class_folder in enumerate(self.classes):
            class_folder_path = os.path.join(root_dir, class_folder)
            for img_name in sorted(os.listdir(class_folder_path)):
                if is_image_file(img_name):
                    self.image_paths.append(os.path.join(class_folder_path, img_name))
                    self.labels.append(label_idx)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.transform(load_image(self.image_paths[idx])), self.labels[idx]


@dataclass
class DataSplits:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    classes: list[str]
    sizes: dict[str, int] = field(default_factory=dict)


def split_indices(
    labels: Sequence[int], val_size: float = 0.15, test_size: float = 0.15, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/val/test split of sample indices. Every class appears in every split."""
    labels = np.asarray(labels)
    n_classes = len(np.unique(labels))
    try:
        outer = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        rest, test = next(outer.split(np.zeros(len(labels)), labels))
        inner = StratifiedShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
        train_rel, val_rel = next(inner.split(np.zeros(len(rest)), labels[rest]))
    except ValueError as e:
        raise ValueError(
            f"Not enough images to split {len(labels)} samples across {n_classes} classes into "
            f"train/val/test ({e}). Add more images per class or adjust --val-size/--test-size."
        ) from e
    return rest[train_rel], rest[val_rel], test


def load_data(
    data_path: str | Path,
    batch_size: int,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    num_workers: int = 2,
) -> DataSplits:
    """Build stratified train/val/test loaders. Augmentation is applied to the training split only."""
    eval_ds = ImageDataset(root_dir=data_path, transform=eval_transform)
    if len(eval_ds.classes) < 2:
        raise ValueError(
            f"Found {len(eval_ds.classes)} class folder(s) in {str(data_path)!r}; "
            "classification needs at least 2. See README.md for the expected layout."
        )
    # A second view of the same files (same sorted order) with training augmentation.
    train_ds = ImageDataset(root_dir=data_path, transform=train_transform) if augment else eval_ds

    train_idx, val_idx, test_idx = split_indices(eval_ds.labels, val_size, test_size, seed)

    loader_args = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    generator = torch.Generator().manual_seed(seed)
    return DataSplits(
        train_loader=DataLoader(Subset(train_ds, train_idx), shuffle=True, generator=generator, **loader_args),
        val_loader=DataLoader(Subset(eval_ds, val_idx), shuffle=False, **loader_args),
        test_loader=DataLoader(Subset(eval_ds, test_idx), shuffle=False, **loader_args),
        classes=eval_ds.classes,
        sizes={"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
    )
