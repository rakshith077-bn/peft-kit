import math

import pytest
import torch

import peftkit.finetune as finetune
from peftkit.data import load_data
from peftkit.finetune import _trainable_state, evaluate_model, train_model
from peftkit.model import prepare_model


@pytest.fixture
def data(tiny_dataset):
    return load_data(str(tiny_dataset), batch_size=4, num_workers=0)


def test_train_without_validation_returns_history(data, device):
    model = prepare_model(device, num_labels=2)
    result = train_model(model, data.train_loader, device, num_epochs=2)
    assert [h["epoch"] for h in result.history] == [1, 2]
    assert all(math.isfinite(h["train_loss"]) for h in result.history)
    assert result.best_epoch == 2


def test_train_with_validation_records_val_metrics(data, device):
    model = prepare_model(device, num_labels=2)
    result = train_model(model, data.train_loader, device, num_epochs=2, val_loader=data.val_loader)
    for h in result.history:
        assert math.isfinite(h["val_loss"]) and 0 <= h["val_accuracy"] <= 1


def test_train_updates_lora_but_not_frozen_weights(data, device):
    model = prepare_model(device, num_labels=2)
    before = {n: p.clone() for n, p in model.named_parameters() if "lora_B" in n}
    frozen = model.base_model.model.vit.embeddings.patch_embeddings.projection.weight
    frozen_before = frozen.clone()

    train_model(model, data.train_loader, device, num_epochs=1)

    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
    assert torch.equal(frozen_before, frozen)


def _scripted_validation(monkeypatch, losses):
    """Make validation return the given losses in order, and snapshot the weights at each epoch."""
    snapshots, it = [], iter(losses)

    def fake_eval(model, loader, device, **kwargs):
        snapshots.append(_trainable_state(model))
        return {"loss": next(it), "accuracy": 0.5}

    monkeypatch.setattr(finetune, "evaluate_model", fake_eval)
    return snapshots


def test_best_epoch_weights_are_restored(monkeypatch, data, device):
    snapshots = _scripted_validation(monkeypatch, [0.5, 0.3, 0.9, 0.8])
    model = prepare_model(device, num_labels=2)
    result = train_model(model, data.train_loader, device, num_epochs=4, val_loader=data.val_loader)

    assert result.best_epoch == 2
    final = _trainable_state(model)
    assert all(torch.equal(final[n], snapshots[1][n]) for n in final)
    assert not all(torch.equal(final[n], snapshots[3][n]) for n in final)


def test_early_stopping(monkeypatch, data, device):
    _scripted_validation(monkeypatch, [0.5, 0.3, 0.9, 0.8, 0.1, 0.1])
    model = prepare_model(device, num_labels=2)
    result = train_model(model, data.train_loader, device, num_epochs=6, val_loader=data.val_loader, patience=2)
    assert len(result.history) == 4  # epochs 3 and 4 did not improve on epoch 2
    assert result.best_epoch == 2


def test_training_can_overfit_tiny_batch(device):
    """Sanity check that the loop learns: loss on a fixed batch should drop."""
    loader = [(torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 0, 1]))]
    model = prepare_model(device, num_labels=2)
    result = train_model(model, loader, device, num_epochs=30, lr=1e-3, warmup_ratio=0)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


class AlwaysClassZero(torch.nn.Module):
    def forward(self, pixel_values):
        out = torch.zeros(pixel_values.shape[0], 2)
        out[:, 0] = 1.0
        return type("Out", (), {"logits": out})()


def test_evaluate_per_class_metrics_and_confusion_matrix(device):
    loader = [(torch.zeros(4, 3, 2, 2), torch.tensor([0, 0, 0, 1]))]
    m = evaluate_model(AlwaysClassZero(), loader, device, class_names=["cat", "dog"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["cat"] == pytest.approx({"precision": 0.75, "recall": 1.0, "f1": 6 / 7, "support": 3})
    assert m["per_class"]["dog"] == pytest.approx({"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1})
    assert m["macro_f1"] == pytest.approx(3 / 7)
    assert m["confusion_matrix"] == [[3, 0], [1, 0]]


def test_evaluate_is_deterministic_on_real_model(data, device):
    model = prepare_model(device, num_labels=2)
    assert evaluate_model(model, data.test_loader, device) == evaluate_model(model, data.test_loader, device)


def test_evaluate_empty_loader_raises(device):
    with pytest.raises(ValueError, match="empty"):
        evaluate_model(AlwaysClassZero(), [], device)
