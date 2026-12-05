import pytest
import torch
from PIL import Image

from peftkit.predict import Predictor, collect_images
from peftkit.utilities import transformations
from tests.conftest import CLASSES, make_tiny_vit


@pytest.fixture
def predictor(saved_model, device):
    return Predictor(str(saved_model[0]), device=device, base_model_factory=make_tiny_vit)


def test_predicts_class_names_with_confidence(predictor, tiny_dataset):
    files = sorted(str(p) for p in tiny_dataset.rglob("*.jpg"))[:3]
    results = predictor.predict(files)
    assert len(results) == 3
    for preds in results:
        assert len(preds) == 1
        assert preds[0]["label"] in CLASSES
        assert 0 <= preds[0]["confidence"] <= 1


def test_top_k_sorted_sums_to_one_and_is_clamped(predictor, tiny_dataset):
    file = str(next(tiny_dataset.rglob("*.jpg")))
    preds = predictor.predict([file], top_k=10)[0]
    assert len(preds) == len(CLASSES)
    assert preds[0]["confidence"] >= preds[1]["confidence"]
    assert sum(p["confidence"] for p in preds) == pytest.approx(1.0)


def test_matches_model_argmax(predictor, saved_model, tiny_dataset):
    file = next(tiny_dataset.rglob("*.jpg"))
    _, model = saved_model
    with torch.no_grad():
        logits = model(pixel_values=transformations(Image.open(file).convert("RGB")).unsqueeze(0)).logits
    assert predictor.predict([str(file)])[0][0]["label"] == CLASSES[logits.argmax().item()]


def test_accepts_pil_images_and_batches(predictor):
    images = [Image.new("RGB", (50, 30)), Image.new("L", (20, 20))] * 3
    assert len(predictor.predict(images, batch_size=4)) == 6


def test_collect_images_expands_folders_and_skips_junk(tiny_dataset):
    (tiny_dataset / "cat" / ".DS_Store").write_bytes(b"x")
    files = collect_images([str(tiny_dataset)])
    assert len(files) == 16 and all(f.endswith(".jpg") for f in files)


def test_collect_images_missing_path():
    with pytest.raises(FileNotFoundError):
        collect_images(["/nonexistent/image.jpg"])
