"""End-to-end tests with the real pretrained base model. They download it (about 350 MB, cached afterwards), so
they are skipped by default; run them with ``pytest -m e2e``. CI runs them in a separate job."""

import json

import pytest
import torch
from typer.testing import CliRunner

from peftkit.cli import app
from peftkit.model import BASE_MODEL_NAME, detect_target_modules, load_base_model
from peftkit.predict import Predictor

pytestmark = pytest.mark.e2e
runner = CliRunner()


def test_pretrained_model_gets_query_value_adapters():
    model = load_base_model(num_labels=2)
    targets = detect_target_modules(model)
    assert targets in (["q_proj", "v_proj"], ["query", "value"])
    n_layers = model.config.num_hidden_layers
    names = [name for name, _ in model.named_modules()]
    for target in targets:
        assert sum(name.endswith("." + target) for name in names) == n_layers


def test_train_predict_reload(tiny_dataset, tmp_path):
    out = tmp_path / "model"
    result = runner.invoke(
        app,
        [
            "train",
            "--data-path",
            str(tiny_dataset),
            "--num-epochs",
            "1",
            "--batch-size",
            "8",
            "--num-workers",
            "0",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    meta = json.loads((out / "peftkit.json").read_text())
    assert meta["base_model"] == BASE_MODEL_NAME
    assert meta["hyperparameters"]["lora_target_modules"] in (["q_proj", "v_proj"], ["query", "value"])

    images = sorted(str(p) for p in tiny_dataset.rglob("*.jpg"))[:4]
    first = Predictor(out, device=torch.device("cpu")).predict(images, top_k=2)
    again = Predictor(out, device=torch.device("cpu")).predict(images, top_k=2)
    assert first == again  # reloading the saved adapter gives identical predictions
    for preds in first:
        assert {p["label"] for p in preds} == {"cat", "dog"}
        assert sum(p["confidence"] for p in preds) == pytest.approx(1, abs=1e-4)
