from peftkit.data import ImageDataset
from peftkit.extract import extract_scores
from peftkit.model import prepare_model
from tests.helpers import CLASSES, IMAGES_PER_CLASS


def test_extract_scores_shape_and_labels(tiny_dataset, device):
    model = prepare_model(device, num_labels=2)
    ds = ImageDataset(str(tiny_dataset))
    df = extract_scores(model, ds, device, batch_size=3)

    assert len(df) == len(CLASSES) * IMAGES_PER_CLASS
    assert list(df.columns) == [0, 1, "label"]
    assert df["label"].tolist() == [ds.classes[i] for i in ds.labels]
    assert df.drop(columns="label").notna().all().all()


def test_extract_scores_uses_class_names_as_columns(tiny_dataset, device):
    model = prepare_model(device, num_labels=2)
    df = extract_scores(model, ImageDataset(str(tiny_dataset)), device, class_names=["a", "b"])
    assert list(df.columns) == ["a", "b", "label"]
