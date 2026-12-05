import datetime
import logging
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import typer
from lion_pytorch import Lion
from rich.console import Console
from rich.table import Table
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from typing_extensions import Annotated

import peftkit
from peftkit.load_dataset import ImageDataset
from peftkit.model import BASE_MODEL_NAME, get_device, prepare_model, save_finetuned
from peftkit.utilities import train_transformations, transformations

console = Console()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class DataSplits:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    classes: list
    sizes: dict = field(default_factory=dict)


def split_indices(labels, val_size=0.15, test_size=0.15, seed=42):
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


def load_data(data_path, batch_size, val_size=0.15, test_size=0.15, seed=42, augment=True, num_workers=0):
    """Build stratified train/val/test loaders. Augmentation is applied to the training split only."""
    eval_ds = ImageDataset(root_dir=data_path, transform=transformations)
    if len(eval_ds.classes) < 2:
        raise ValueError(
            f"Found {len(eval_ds.classes)} class folder(s) in {data_path!r}; "
            "classification needs at least 2. See README.md for the expected layout."
        )
    # A second view of the same files (same sorted order) with training augmentation.
    train_ds = ImageDataset(root_dir=data_path, transform=train_transformations) if augment else eval_ds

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


@dataclass
class TrainResult:
    history: list   # one dict per epoch: epoch, train_loss, val_loss, val_accuracy
    best_epoch: int  # epoch whose weights the model holds after training (1-based)


def _trainable_state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def _restore_trainable_state(model, state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n])


def train_model(model, train_loader, device, num_epochs, lr=1e-4, val_loader=None, patience=None, warmup_ratio=0.1):
    """Train with Lion and a cosine LR schedule with warmup.

    With val_loader, the model is scored after every epoch, the weights with the lowest validation loss
    are restored at the end, and training stops early after `patience` epochs without improvement.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = Lion(trainable, lr=lr, weight_decay=1e-2)
    total_steps = max(1, num_epochs * len(train_loader))
    scheduler = get_cosine_schedule_with_warmup(opt, int(warmup_ratio * total_steps), total_steps)
    criterion = nn.CrossEntropyLoss()

    history, best_loss, best_epoch, best_state, stale = [], float("inf"), num_epochs, None, 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_start = time.time()
        train_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False):
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            loss = criterion(model(pixel_values=images).logits, labels)
            loss.backward()
            opt.step()
            scheduler.step()
            train_loss += loss.item()

        record = {"epoch": epoch, "train_loss": train_loss / len(train_loader)}
        line = f"Epoch {epoch}: train loss {record['train_loss']:.4f}"

        if val_loader is not None:
            val = evaluate_model(model, val_loader, device, verbose=False)
            record.update(val_loss=val["loss"], val_accuracy=val["accuracy"])
            line += f" | val loss {val['loss']:.4f} | val acc {val['accuracy']:.2%}"
            if val["loss"] < best_loss:
                best_loss, best_epoch, best_state, stale = val["loss"], epoch, _trainable_state(model), 0
                line += " (best)"
            else:
                stale += 1

        history.append(record)
        console.print(f"{line} | {time.time() - epoch_start:.1f}s")

        if patience is not None and val_loader is not None and stale >= patience:
            console.print(f"No improvement for {patience} epochs; stopping early.")
            break

    if best_state is not None:
        _restore_trainable_state(model, best_state)
        console.print(f"Restored weights from epoch {best_epoch} (lowest validation loss).")
    else:
        best_epoch = len(history)

    return TrainResult(history=history, best_epoch=best_epoch)


def evaluate_model(model, loader, device, class_names=None, verbose=True):
    """Score the model. Returns loss, accuracy, macro_f1, per-class precision/recall/f1/support
    and the confusion matrix (rows = true class, columns = predicted)."""
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(pixel_values=images).logits
            total_loss += criterion(logits, labels).item()
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    if not y_true:
        raise ValueError("Evaluation set is empty; add more images per class.")

    n_classes = logits.shape[1]
    names = list(class_names) if class_names else [str(i) for i in range(n_classes)]
    report = classification_report(
        y_true, y_pred, labels=list(range(n_classes)), target_names=names, output_dict=True, zero_division=0
    )
    metrics = {
        "loss": total_loss / len(y_true),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {
            name: {"precision": report[name]["precision"], "recall": report[name]["recall"],
                   "f1": report[name]["f1-score"], "support": int(report[name]["support"])}
            for name in names
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist(),
    }
    if verbose:
        print_metrics(metrics)
    return metrics


def print_metrics(metrics, title="Test results"):
    table = Table(title=f"{title}: accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.3f}, "
                        f"loss {metrics['loss']:.4f}")
    for col in ("Class", "Precision", "Recall", "F1", "Images"):
        table.add_column(col, justify="left" if col == "Class" else "right")
    for name, m in metrics["per_class"].items():
        table.add_row(name, f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}", str(m["support"]))
    console.print(table)


def main(
    data_path: Annotated[str, typer.Option(help="Dataset folder with one sub-folder of images per class. See README.md.")],
    num_epochs: Annotated[int, typer.Option(help="Maximum number of training epochs.")] = 10,
    batch_size: Annotated[int, typer.Option(help="Batch size.")] = 16,
    lr: Annotated[float, typer.Option(help="Peak learning rate for the Lion optimizer.")] = 1e-4,
    lora_r: Annotated[int, typer.Option(help="LoRA rank (alpha is set to 2x rank).")] = 8,
    patience: Annotated[int, typer.Option(help="Stop after this many epochs without validation improvement.")] = 3,
    val_size: Annotated[float, typer.Option(help="Fraction of images held out for validation.")] = 0.15,
    test_size: Annotated[float, typer.Option(help="Fraction of images held out for the final test.")] = 0.15,
    augment: Annotated[bool, typer.Option(help="Random crop/flip/colour augmentation on training images. "
                                               "Disable for data where flips change meaning (text, digits).")] = True,
    num_workers: Annotated[int, typer.Option(help="Background processes for loading images.")] = 2,
    seed: Annotated[int, typer.Option(help="Random seed for splits, augmentation and initialisation.")] = 42,
    output: Annotated[str, typer.Option(help="Folder to save the fine-tuned model in.")] = "peftkit_model",
):
    logging.getLogger("transformers").setLevel(logging.ERROR)
    set_seed(seed)
    device = get_device()
    console.print(f"Using device: {device}")

    data = load_data(data_path, batch_size, val_size, test_size, seed, augment, num_workers)
    console.print(f"Classes ({len(data.classes)}): {', '.join(data.classes)}")
    console.print(f"Images: {data.sizes['train']} train / {data.sizes['val']} val / {data.sizes['test']} test")

    model = prepare_model(device, len(data.classes), r=lora_r, class_names=data.classes)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    started = time.time()
    result = train_model(model, data.train_loader, device, num_epochs, lr, data.val_loader, patience)
    metrics = evaluate_model(model, data.test_loader, device, class_names=data.classes)

    save_finetuned(
        model, output, data.classes,
        base_model_name=BASE_MODEL_NAME,
        peftkit_version=peftkit.__version__,
        trained_at=datetime.datetime.now().isoformat(timespec="seconds"),
        training_seconds=round(time.time() - started, 1),
        dataset={"path": data_path, **data.sizes},
        hyperparameters={"num_epochs": num_epochs, "batch_size": batch_size, "lr": lr, "lora_r": lora_r,
                         "patience": patience, "augment": augment, "seed": seed},
        best_epoch=result.best_epoch,
        history=result.history,
        test_metrics=metrics,
    )
    console.print(f"Saved model to {output}/")


app = typer.Typer()
app.command()(main)

if __name__ == '__main__':
    app()
