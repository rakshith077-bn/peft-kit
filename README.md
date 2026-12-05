# PeftKit: LoRA Fine-Tuning of Vision Transformers for Image Classification

Fine-tune Google's ViT (`google/vit-base-patch16-224`) on your own image folders using LoRA adapters and the Lion optimizer. Only about 0.35% of the model's parameters are trained, and a fine-tuned model saves to roughly 1 MB.

## Getting Started

Requires **Python 3.10** (newer versions have had dependency issues).

```bash
python3.10 -m venv venv
source venv/bin/activate
./peft.sh            # installs pinned dependencies + PeftKit itself
```

or manually: `pip install -r requirements.txt && pip install -e ".[dev]"`.

GPU training is automatic: CUDA on NVIDIA, MPS on Apple Silicon, otherwise CPU. No extra packages are needed.

## Usage

### 1. Train

```bash
peftkit-train --data-path <dataset_path> --num-epochs 10 --output peftkit_model
```

The data is split 70/15/15 into train / validation / test (stratified by class). After each epoch the model is scored on the validation set; the best epoch's weights are kept, and training stops early after `--patience` epochs without improvement. Test results, with per-class precision, recall and F1, are printed at the end.

Useful options (`peftkit-train --help` for all): `--lr`, `--lora-r`, `--batch-size`, `--patience`, `--no-augment` (use for text or digits, where flipping changes meaning), `--seed`.

**Memory:** on machines with 8 GB of RAM (e.g. base M1 Macs), keep `--batch-size` at 16 or below. Larger batches push the system into swap and training becomes 10x+ slower. Reference: TF Flowers (3,670 images) trains at about 4-5 minutes per epoch on an M1 with batch size 16.

### 2. Predict

```bash
peftkit-predict photo.jpg more_photos/ --model-dir peftkit_model --top-k 3
peftkit-predict photo.jpg --json
```

From Python:

```python
from peftkit.predict import Predictor
predictor = Predictor("peftkit_model")
predictor.predict(["photo.jpg"], top_k=3)
# [[{"label": "roses", "confidence": 0.97}, ...]]
```

### 3. Extract features

```bash
peftkit-extract --data-path <dataset_path> --model-dir peftkit_model --output embeddings.csv
```

Writes one row per image: the model's output score for each class, plus a `label` column.

### Dataset format

```
dataset_path
├── class1
│   ├── img001.jpg
│   └── ...
├── class2
└── ...
```

At least 2 class folders are required. Folder names become the class names. Non-image files (e.g. `.DS_Store`, `LICENSE.txt`) are ignored.

### Saved model

`--output` is a folder containing:

| File | Contents |
| --- | --- |
| `adapter_model.safetensors` | Trained LoRA adapters and classifier head |
| `adapter_config.json` | LoRA settings |
| `peftkit.json` | Class names, base model, hyperparameters, training history and test metrics |

The base ViT is downloaded from Hugging Face on first use and cached.

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use a tiny ViT and generated images, so they run in seconds and need no downloads or GPU.

If you identify an error, a possible fix or improvement, open a clearly defined pull request. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

## License
This project is open source and available under the [MIT License](LICENSE).
