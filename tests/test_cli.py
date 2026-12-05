import json

import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

import peftkit.feature_extraction as feature_extraction
import peftkit.finetune as finetune
import peftkit.predict as predict
from tests.conftest import CLASSES, write_images

runner = CliRunner()


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    for module in (finetune, predict, feature_extraction):
        monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))


@pytest.fixture
def trained(tiny_dataset, tmp_path):
    out = tmp_path / "model"
    result = runner.invoke(finetune.app, [
        "--data-path", str(tiny_dataset), "--num-epochs", "2", "--batch-size", "4",
        "--num-workers", "0", "--output", str(out),
    ])
    assert result.exit_code == 0, result.output
    return out, result


@pytest.mark.parametrize("app,flags", [
    (finetune.app, ["--data-path", "--num-epochs", "--lr", "--lora-r", "--patience", "--no-augment", "--output"]),
    (predict.app, ["--model-dir", "--top-k", "--json"]),
    (feature_extraction.app, ["--model-dir", "--data-path", "--output"]),
])
def test_help(app, flags):
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for flag in flags:
        assert flag in result.output


def test_train_saves_model_with_metadata(trained):
    out, result = trained
    assert "Test results" in result.output
    meta = json.loads((out / "peftkit.json").read_text())
    assert meta["class_names"] == list(CLASSES)
    assert set(meta["test_metrics"]["per_class"]) == set(CLASSES)
    assert meta["dataset"]["train"] + meta["dataset"]["val"] + meta["dataset"]["test"] == 16
    assert 1 <= meta["best_epoch"] <= 2
    assert meta["hyperparameters"]["lora_r"] == 8
    assert (out / "adapter_model.safetensors").exists()


def test_predict_json(trained, tiny_dataset):
    out, _ = trained
    result = runner.invoke(predict.app, [str(tiny_dataset / "cat"), "--model-dir", str(out), "--json", "--top-k", "2"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    assert len(rows) == 8
    assert {p["label"] for p in rows[0]["predictions"]} == set(CLASSES)


def test_predict_table(trained, tiny_dataset):
    out, _ = trained
    result = runner.invoke(predict.app, [str(tiny_dataset / "dog" / "0.jpg"), "--model-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "0.jpg" in result.output


def test_extract_features(trained, tiny_dataset, tmp_path):
    out, _ = trained
    csv = tmp_path / "features.csv"
    result = runner.invoke(feature_extraction.app, [
        "--model-dir", str(out), "--data-path", str(tiny_dataset), "--output", str(csv),
    ])
    assert result.exit_code == 0, result.output
    df = pd.read_csv(csv)
    assert len(df) == 16 and list(df.columns) == ["0", "1", "label"]


def test_train_rejects_single_class_dataset(tmp_path):
    write_images(tmp_path / "data" / "only", 10)
    result = runner.invoke(finetune.app, ["--data-path", str(tmp_path / "data"), "--num-workers", "0"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
