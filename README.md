# PeftKit

[![CI](https://github.com/rakshith077-bn/peft-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/rakshith077-bn/peft-kit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**LoRA fine-tuning of Vision Transformers for image classification.**

PeftKit fine-tunes Google's ViT (`google/vit-base-patch16-224`) on your own image folders. It uses
[LoRA](https://arxiv.org/abs/2106.09685), which trains small low-rank adapter matrices instead of the full model,
together with the [Lion](https://arxiv.org/abs/2302.06675) optimizer. Only about 0.35% of the model's parameters
are trained, and a fine-tuned model saves to roughly 1 MB.

## Installation

Requires Python 3.11–3.13.

```bash
git clone https://github.com/rakshith077-bn/peft-kit && cd peft-kit
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

For development, use [uv](https://docs.astral.sh/uv/) to get the exact dependency versions that CI tests
(`uv sync --extra dev`), or run `./install.sh` to install with pip.

GPU training is automatic: CUDA on NVIDIA, MPS on Apple Silicon, otherwise CPU. No extra packages are needed.

## Usage

Run `peftkit --help` to list the commands, or `peftkit <command> --help` for a command's options.

### 1. Train

```bash
peftkit train --data-path <dataset_path> --num-epochs 10 --output peftkit_model
```

The data is split 70/15/15 into train / validation / test (stratified by class). After each epoch the model is
scored on the validation set; the best epoch's weights are kept, and training stops early after `--patience`
epochs without improvement. Test results, with per-class precision, recall and F1, are printed at the end.

Useful options: `--lr`, `--lora-r`, `--batch-size`, `--patience`, `--seed`, and `--no-augment` (use it for text
or digits, where flipping an image changes its meaning).

LoRA adapts the attention query and value projections of every layer. PeftKit finds them from the model's own
layer names, and `--lora-targets` overrides the choice (e.g. `--lora-targets q_proj,k_proj,v_proj`).

**Memory:** on machines with 8 GB of RAM (e.g. base M1 Macs), keep `--batch-size` at 16 or below. Larger batches
push the system into swap and training becomes 10x+ slower. For reference, [TF Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers)
(3,670 images, 5 classes) trains at about 4–5 minutes per epoch on an M1 with batch size 16.

### 2. Predict

```bash
peftkit predict photo.jpg more_photos/ --model-dir peftkit_model --top-k 3
peftkit predict photo.jpg --json
```

From Python:

```python
from peftkit.predict import Predictor

predictor = Predictor("peftkit_model")
predictor.predict(["photo.jpg"], top_k=3)
# [[{"label": "roses", "confidence": 0.97}, ...]]
```

### 3. Export scores

```bash
peftkit extract --data-path <dataset_path> --model-dir peftkit_model --output scores.csv
```

Writes one row per image: the model's raw score (logit) for each class, one column per class name, plus a
`label` column with the image's folder name.

## Dataset format

```
dataset_path
├── class1
│   ├── img001.jpg
│   └── ...
├── class2
└── ...
```

At least 2 class folders are required, and folder names become the class names. Non-image files
(e.g. `.DS_Store`, `LICENSE.txt`) are ignored. To try PeftKit quickly, download
[TF Flowers](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) and extract
it. It already uses this layout.

## Saved model

`--output` is a folder containing:

| File | Contents |
| --- | --- |
| `adapter_model.safetensors` | Trained LoRA adapters and classifier head |
| `adapter_config.json` | LoRA settings |
| `peftkit.json` | Class names, base model, library versions, hyperparameters, training history and test metrics |

The base ViT is downloaded from Hugging Face on first use and cached.

A saved model needs a transformers version with the same layer names as the one it was trained with. transformers
5.9 renamed ViT's attention layers, so models trained on earlier versions (including all PeftKit 0.3 models) need
retraining.

## Project structure

```
src/peftkit/
├── cli.py         # `peftkit` command and subcommands
├── data.py        # image-folder dataset and stratified splits
├── transforms.py  # preprocessing and training augmentation
├── model.py       # LoRA setup, saving and loading
├── finetune.py    # training loop, evaluation, `peftkit train`
├── predict.py     # Predictor class, `peftkit predict`
└── extract.py     # per-class score export, `peftkit extract`
tests/             # pytest suite (tiny ViT, no downloads)
```

## Development

```bash
uv sync --extra dev          # exact versions from uv.lock (or: pip install -e ".[dev]")
uv run pre-commit install    # run ruff on every commit
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests use a tiny ViT and generated images, so they run in seconds and need no downloads or GPU.
`uv run pytest -m e2e` also runs the end-to-end tests, which fine-tune the real pretrained model (about 350 MB
download).

CI runs the tests on Linux, macOS and Windows with Python 3.11–3.13, against the lowest supported dependency
versions, and end to end. A nightly job tests the newest release of every dependency.

## Roadmap

PeftKit is working towards a stable v1.0 with support for any Hugging Face image backbone, more PEFT methods, YAML
configs, mixed precision, export and a PyPI release. See the [roadmap](docs/roadmap.md) and the
[design decisions](docs/adr/README.md).

## Contributing

Bug reports, fixes and improvements are welcome. See [CONTRIBUTING.md](docs/CONTRIBUTING.md). Please report security
issues privately, as described in [SECURITY.md](SECURITY.md).

## License

Released under the [MIT License](LICENSE).
