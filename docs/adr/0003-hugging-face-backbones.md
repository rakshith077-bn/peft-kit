# 0003. Hugging Face image classifiers as backbones

* Status: Accepted
* Date: 2026-12-12

## Context
v0.3.0 supports only `google/vit-base-patch16-224`. Users want other backbones (DeiT, BEiT, Swin, ConvNeXt,
DINOv2, …). Two large ecosystems provide them: Hugging Face `transformers` and `timm`.

## Decision
For v1.0, any model loadable with `AutoModelForImageClassification` is supported, together with its
`AutoImageProcessor` for input size and normalisation. LoRA target modules are detected from the model, and users
can override them. A `timm` backend may be added after v1.0 behind an optional extra.

## Consequences
* One loading, saving and Hub path. `peft` integrates natively with transformers models.
* Models that exist only in timm aren't available in v1.0.

## Alternatives considered
* **timm first:** a wide model zoo, but its integration with peft and the Hub is less direct.
* **Both in v1.0:** doubles the testing surface before the core is stable.
