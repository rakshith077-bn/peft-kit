from peftkit.feature_extraction import extract_features
from peftkit.load_dataset import ImageDataset
from peftkit.model import prepare_model
from tests.conftest import CLASSES, IMAGES_PER_CLASS


def test_extract_features_shape_and_labels(tiny_dataset, device):
    model = prepare_model(device, num_labels=2)
    model.eval()
    ds = ImageDataset(str(tiny_dataset))
    df = extract_features(model, ds, device, batch_size=3)

    assert len(df) == len(CLASSES) * IMAGES_PER_CLASS
    assert list(df.columns) == [0, 1, "label"]
    assert df["label"].tolist() == ds.labels
    assert df.drop(columns="label").notna().all().all()
