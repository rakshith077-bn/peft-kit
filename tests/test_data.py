import numpy as np
import pytest
import torch
from PIL import Image

from peftkit.data import ImageDataset, load_data, load_image, split_indices
from peftkit.transforms import eval_transform, train_transform
from tests.helpers import CLASSES, IMAGES_PER_CLASS, write_images

TOTAL = len(CLASSES) * IMAGES_PER_CLASS


def test_discovers_classes_and_labels(tiny_dataset):
    ds = ImageDataset(str(tiny_dataset))
    assert ds.classes == list(CLASSES)
    assert len(ds) == TOTAL
    assert sorted(set(ds.labels)) == [0, 1]


def test_item_is_normalized_224_tensor(tiny_dataset):
    img, label = ImageDataset(str(tiny_dataset))[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    assert img.min() < 0  # normalisation applied, not raw [0, 1]
    assert label in (0, 1)


def test_skips_non_image_files_and_hidden_folders(tiny_dataset):
    (tiny_dataset / "cat" / ".DS_Store").write_bytes(b"junk")
    (tiny_dataset / "cat" / "notes.txt").write_text("not an image")
    (tiny_dataset / ".hidden").mkdir()
    (tiny_dataset / "LICENSE.txt").write_text("top-level file, not a class")

    ds = ImageDataset(str(tiny_dataset))
    assert ds.classes == list(CLASSES)
    assert len(ds) == TOTAL
    for i in range(len(ds)):
        ds[i]  # must not raise


def test_two_instances_line_up(tiny_dataset):
    a, b = ImageDataset(str(tiny_dataset)), ImageDataset(str(tiny_dataset))
    assert a.image_paths == b.image_paths and a.labels == b.labels


def test_exif_rotation_is_applied(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 degrees
    Image.new("RGB", (40, 20)).save(path, exif=exif)
    assert load_image(path).size == (20, 40)


def test_grayscale_and_rgba_become_rgb(tmp_path):
    Image.new("L", (10, 10)).save(tmp_path / "g.png")
    Image.new("RGBA", (10, 10)).save(tmp_path / "a.png")
    assert load_image(tmp_path / "g.png").mode == "RGB"
    assert load_image(tmp_path / "a.png").mode == "RGB"


def test_split_indices_disjoint_complete_and_stratified():
    labels = np.repeat([0, 1, 2], 20)
    train, val, test = split_indices(labels, val_size=0.15, test_size=0.15, seed=0)
    assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
    assert len(train) + len(val) + len(test) == 60
    for part in (train, val, test):
        assert set(labels[part]) == {0, 1, 2}
    assert len(test) == 9 and len(val) == 9


def test_split_too_small_gives_clear_error():
    with pytest.raises(ValueError, match="Not enough images"):
        split_indices([0, 0, 1, 1], val_size=0.15, test_size=0.15)


def test_load_data_builds_three_loaders(tiny_dataset):
    data = load_data(str(tiny_dataset), batch_size=2, num_workers=0)
    assert data.classes == list(CLASSES)
    assert sum(data.sizes.values()) == TOTAL
    assert data.sizes == {
        "train": len(data.train_loader.dataset),
        "val": len(data.val_loader.dataset),
        "test": len(data.test_loader.dataset),
    }
    images, labels = next(iter(data.train_loader))
    assert images.shape == (2, 3, 224, 224)


def test_augmentation_only_on_training_split(tiny_dataset):
    data = load_data(str(tiny_dataset), batch_size=2, num_workers=0, augment=True)
    assert data.train_loader.dataset.dataset.transform is train_transform
    assert data.val_loader.dataset.dataset.transform is eval_transform
    assert data.test_loader.dataset.dataset.transform is eval_transform

    plain = load_data(str(tiny_dataset), batch_size=2, num_workers=0, augment=False)
    assert plain.train_loader.dataset.dataset.transform is eval_transform


def test_load_data_is_reproducible(tiny_dataset):
    a = load_data(str(tiny_dataset), batch_size=2, num_workers=0, seed=1)
    b = load_data(str(tiny_dataset), batch_size=2, num_workers=0, seed=1)
    assert list(a.test_loader.dataset.indices) == list(b.test_loader.dataset.indices)


def test_single_class_dataset_is_rejected(tmp_path):
    write_images(tmp_path / "data" / "only", 10)
    with pytest.raises(ValueError, match="at least 2"):
        load_data(str(tmp_path / "data"), batch_size=2, num_workers=0)
