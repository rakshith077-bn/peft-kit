import json
import re

import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

import peftkit
import peftkit.extract as extract
import peftkit.finetune as finetune
import peftkit.predict as predict
from peftkit.cli import app
from tests.helpers import CLASSES, write_images

runner = CliRunner()
# Rich colours help text when it detects CI (e.g. GITHUB_ACTIONS), which splits flags like "--data-path" with
# escape codes. Compare against the text with colours removed.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    for module in (finetune, predict, extract):
        monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))


@pytest.fixture
def trained(tiny_dataset, tmp_path):
    out = tmp_path / "model"
    result = runner.invoke(
        app,
        [
            "train",
            "--data-path",
            str(tiny_dataset),
            "--num-epochs",
            "2",
            "--batch-size",
            "4",
            "--num-workers",
            "0",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    return out, result


def test_no_args_shows_commands():
    result = runner.invoke(app, [])
    for command in ("train", "predict", "extract"):
        assert command in plain(result.output)


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert peftkit.__version__ in result.output


@pytest.mark.parametrize(
    "command,flags",
    [
        ("train", ["--data-path", "--num-epochs", "--lr", "--lora-r", "--patience", "--no-augment", "--output"]),
        ("predict", ["--model-dir", "--top-k", "--json"]),
        ("extract", ["--model-dir", "--data-path", "--output"]),
    ],
)
def test_help(command, flags):
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0
    for flag in flags:
        assert flag in plain(result.output)


def test_train_saves_model_with_metadata(trained):
    out, result = trained
    assert "Test results" in result.output
    meta = json.loads((out / "peftkit.json").read_text())
    assert meta["class_names"] == list(CLASSES)
    assert set(meta["test_metrics"]["per_class"]) == set(CLASSES)
    assert meta["dataset"]["train"] + meta["dataset"]["val"] + meta["dataset"]["test"] == 16
    assert 1 <= meta["best_epoch"] <= 2
    assert meta["hyperparameters"]["lora_r"] == 8
    assert meta["peftkit_version"] == peftkit.__version__
    assert (out / "adapter_model.safetensors").exists()


def test_predict_json(trained, tiny_dataset):
    out, _ = trained
    result = runner.invoke(
        app, ["predict", str(tiny_dataset / "cat"), "--model-dir", str(out), "--json", "--top-k", "2"]
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    assert len(rows) == 8
    assert {p["label"] for p in rows[0]["predictions"]} == set(CLASSES)


def test_predict_table(trained, tiny_dataset):
    out, _ = trained
    result = runner.invoke(app, ["predict", str(tiny_dataset / "dog" / "0.jpg"), "--model-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "0.jpg" in result.output


def test_predict_rejects_non_positive_top_k(trained, tiny_dataset):
    out, _ = trained
    result = runner.invoke(app, ["predict", str(tiny_dataset), "--model-dir", str(out), "--top-k", "0"])
    assert result.exit_code != 0


def test_extract_scores(trained, tiny_dataset, tmp_path):
    out, _ = trained
    csv = tmp_path / "scores.csv"
    result = runner.invoke(
        app,
        [
            "extract",
            "--model-dir",
            str(out),
            "--data-path",
            str(tiny_dataset),
            "--output",
            str(csv),
        ],
    )
    assert result.exit_code == 0, result.output
    df = pd.read_csv(csv)
    assert len(df) == 16 and list(df.columns) == [*CLASSES, "label"]
    assert set(df["label"]) == set(CLASSES)


def test_train_rejects_single_class_dataset(tmp_path):
    write_images(tmp_path / "data" / "only", 10)
    result = runner.invoke(app, ["train", "--data-path", str(tmp_path / "data"), "--num-workers", "0"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)


def test_train_lora_targets_option(tiny_dataset, tmp_path):
    from peftkit.model import detect_target_modules
    from tests.helpers import make_tiny_vit

    key = "k_proj" if detect_target_modules(make_tiny_vit(2)) == ["q_proj", "v_proj"] else "key"
    out = tmp_path / "model"
    args = ["train", "--data-path", str(tiny_dataset), "--num-epochs", "1", "--batch-size", "4", "--num-workers", "0"]
    result = runner.invoke(app, [*args, "--output", str(out), "--lora-targets", f" {key} ,"])
    assert result.exit_code == 0, result.output
    assert json.loads((out / "peftkit.json").read_text())["hyperparameters"]["lora_target_modules"] == [key]

    result = runner.invoke(app, [*args, "--output", str(out), "--lora-targets", " , "])
    assert result.exit_code != 0
    assert "at least one layer" in plain(result.output)
