# PeftKit roadmap

Status: **Phase A approved, in progress** · Last updated: 2026-12-12

PeftKit's development follows one lifecycle: **Discovery → Requirements → Design → Build → Verify → Release →
Maintain**. This document holds the discovery findings, the requirements and the delivery plan. Significant design
choices are recorded as [Architecture Decision Records](adr/README.md).

| Phase | Goal | Status |
| --- | --- | --- |
| **A** | Stable, general-purpose image-classification release (v1.0) | In progress |
| Docs site | Hosted documentation for v1.0 | Planned, after Phase A |
| **B** | The same pipeline for tabular datasets | Planned, after Phase A; starts with a research spike |

---

## 1. Discovery (research spike, December 2026)

### 1.1 Starting point: v0.3.0
* About 700 lines in 7 modules (`data`, `transforms`, `model`, `finetune`, `predict`, `extract`, `cli`): clean,
  typed and readable.
* 52 tests, all passing on the pinned stack (Python 3.12, torch 2.5.1, transformers 4.46.3). A tiny ViT keeps them
  to about 5 seconds.
* ruff, pre-commit, GitHub Actions CI on Linux with Python 3.10–3.12, issue and PR templates, a changelog.
* Not on PyPI. Installed only by cloning the repository.

### 1.2 Critical finding: broken on the current ecosystem
The pinned versions date from late 2024. Releases at the time of the spike:

| Package | Pinned | Latest | Minimum Python (latest) |
| --- | --- | --- | --- |
| torch | 2.5.1 | 2.15.0 | 3.11 |
| transformers | 4.46.3 | 5.27.1 (major) | 3.11 |
| peft | 0.21.3 | 0.22.0 | 3.11 |
| numpy / scikit-learn | 2.2 / 1.7 | 2.5 / 1.10 | 3.12 |

On the latest stack (Python 3.13), **28 of the 52 tests fail**. transformers 5 renamed ViT's internal modules
(`attention.query` / `attention.value` → `attention.q_proj` / `attention.v_proj`, `encoder.layer` → `layers`),
while PeftKit hard-codes `TARGET_MODULES = ["query", "value"]`. LoRA then matches nothing, and anyone installing
without the exact pins gets a broken tool.

**Design principle that follows:** nothing architecture-specific is hard-coded. LoRA targets, input size and
normalisation come from the model itself.

### 1.3 Other gaps
1. One fixed backbone (`google/vit-base-patch16-224`) and a fixed 224 px input.
2. Transforms use ImageNet mean/std, whereas ViT-base's own preprocessor most likely expects 0.5/0.5. This could
   quietly cost accuracy; it gets checked in M2.
3. Data: only the `class/image` folder layout. No pre-split folders, label files or Hugging Face datasets, no
   imbalance handling, and no report of corrupt images.
4. Training: no config file, checkpoint/resume, mixed precision, gradient accumulation, multi-GPU or experiment
   logging. Lion is the only optimizer.
5. Outputs: no standalone evaluation, no merged or ONNX export, no Hub push, and no embedding export.
6. Release engineering: no PyPI release, CI on Linux only, nothing that catches breaking upstream releases, no
   security scanning, and no defined public API.

### 1.4 Landscape and positioning
* Hugging Face PEFT documents LoRA image classification as a notebook guide, not as a tool.
* AutoTrain Advanced supports image classification but is a broad, heavyweight platform.
* Community LoRA-ViT repositories and small PyPI packages exist, but none is clearly mature or maintained.

**Positioning:** a focused, dependable, pip-installable tool and library for parameter-efficient image
classification. It offers simple defaults, any modern backbone, reproducible configs, honest evaluation and
portable outputs. It's lighter than AutoTrain and more complete than a notebook.

---

## 2. Requirements (Phase A)

**Users:** ML engineers, researchers and students fine-tuning image classifiers on their own data, on a laptop
(CPU or Apple Silicon) or on one or more GPUs.

**Goals for v1.0**
* Works after a fresh `pip install peftkit` on Linux, macOS and Windows, with current PyTorch and transformers.
* Any Hugging Face image-classification backbone, with LoRA targets and preprocessing detected automatically.
* Reproducible runs from a single config file. Resumable and fast (mixed precision), with a choice of PEFT method.
* Trustworthy evaluation and portable outputs (merged model, ONNX, Hugging Face Hub).
* A stable, documented Python API under semantic versioning.

**Non-goals for v1.0:** segmentation and detection, tabular data (Phase B), and a hosted UI.

**Success metrics**
* CI green on 3 operating systems × every supported Python version.
* At least 90% test coverage.
* Accuracy and training-time benchmarks published for 3 public datasets.
* A new user gets from install to a first trained model in under 10 minutes by following the README.

---

## 3. Design decisions

| ADR | Decision |
| --- | --- |
| [0002](adr/0002-supported-stack.md) | Python 3.11–3.13, torch ≥ 2.6, transformers 5.x, peft ≥ 0.22 |
| [0009](adr/0009-transformers-5-9-minimum.md) | transformers ≥ 5.9, so all saved models share one set of layer names |
| [0003](adr/0003-hugging-face-backbones.md) | Hugging Face `AutoModelForImageClassification` backbones only in v1.0 |
| [0004](adr/0004-single-label-scope.md) | Single-label classification in v1.0; multi-label is a stretch goal |
| [0005](adr/0005-accelerate.md) | 🤗 Accelerate for devices, mixed precision and multi-GPU |
| [0006](adr/0006-yaml-config.md) | YAML run configs validated with pydantic; CLI flags override |
| [0007](adr/0007-pypi-name.md) | Published on PyPI as `peftkit` |
| [0008](adr/0008-delivery-workflow.md) | One branch and pull request per milestone; semantic-versioned pre-releases |

---

## 4. Delivery plan (Phase A)

Each milestone is delivered on its own branch and pull request. It's reviewed and merged before the next one starts,
and it ends in a tagged pre-release.

### M0: Project foundation
* Roadmap and ADRs (this document and [`adr/`](adr/README.md)).
* [`SECURITY.md`](../SECURITY.md), [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md), [`CODEOWNERS`](../.github/CODEOWNERS),
  the [release checklist](release-checklist.md), and [label definitions](../.github/labels.yml).
* [Recommended repository settings](repository-settings.md), for the maintainer to apply.
* *Done when:* merged, and the repository settings are applied.

### M1: Modernise and unbreak → v0.4.0
* Move to the supported stack (ADRs 0002 and 0009). Pins become ranges, and a `uv.lock` gives reproducible development.
* Detect LoRA target modules from the architecture automatically, with an override.
* CI matrix across Linux, macOS and Windows and every supported Python version, plus a nightly job against the
  latest dependency releases.
* An end-to-end smoke test in CI with a small real pretrained checkpoint.
* *Done when:* all tests pass on the latest stack on all 3 operating systems.

### M2: Any backbone, correct preprocessing → v0.5.0
* `--model` accepts any Hugging Face image classifier (ViT, DeiT, BEiT, Swin, ConvNeXt, DINOv2, …).
* Input size and normalisation come from the model's image processor, with augmentation built around them.
* PEFT methods: LoRA (the default), DoRA, LoHa/LoKr and IA³, with rank, alpha, dropout and targets configurable.
* *Done when:* parametrised tests pass over at least 5 architectures and saved models reload exactly.

### M3: Data → v0.6.0
* Input formats: class folders, pre-split `train/val/test` folders, CSV/JSON label manifests, and Hugging Face
  dataset IDs.
* `peftkit inspect`: class counts, corrupt or unreadable images, duplicates, image sizes and imbalance warnings.
* Imbalance handling: class-weighted loss and an optional balanced sampler.
* Stretch goal: multi-label classification.

### M4: Training engine → v0.7.0
* `peftkit train --config run.yaml`: a YAML config with schema validation and CLI overrides.
* Checkpointing and `--resume`.
* Mixed precision (bf16/fp16), gradient accumulation and gradient checkpointing. Optimizer (Lion or AdamW) and
  scheduler are selectable.
* Multi-GPU through Accelerate.
* A JSON run log, with optional TensorBoard, W&B and MLflow extras.

### M5: Evaluation and export → v0.8.0
* `peftkit evaluate`: metrics, confusion matrix, per-class report and calibration, saved as Markdown, CSV and JSON.
* `peftkit export`: merged standalone model, ONNX (with an output-parity test), and push to the Hugging Face Hub.
* `peftkit extract --features`: image embeddings to CSV/Parquet, for downstream tabular analysis.

### M6: Hardening and release → v1.0.0
* A defined public API, `py.typed` with mypy in CI, and a deprecation policy.
* At least 90% coverage, and benchmarks on 3 public datasets published in the repository.
* Release pipeline: PyPI publishing from GitHub Actions, automated GitHub Releases, and CPU/GPU Docker images.
* Security: Dependabot, `pip-audit` and CodeQL in CI, and safetensors-only weight loading.
* In-repository docs: README, `examples/` scripts and notebooks, and CONTRIBUTING.

---

## 5. Maintenance (from v1.0)
* **Supported versions:** the 3 most recent Python minor releases and the 4 most recent torch minor releases, as
  long as upstream ships wheels for them.
* **Dependencies:** a monthly refresh, with the nightly latest-dependency job as an early warning.
* **Issues:** first response within 7 days; security reports handled as described in [`SECURITY.md`](../SECURITY.md).
* **Releases:** semantic versioning. Patch releases go to the latest minor version, and deprecations last at least
  one minor release before removal.

## 6. After Phase A
1. **Documentation site** for v1.0.
2. **Phase B: tabular datasets.** It starts with a research spike comparing LoRA on tabular transformers,
   fine-tuning tabular foundation models, and LLMs over serialised rows.
