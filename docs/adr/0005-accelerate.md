# 0005. Accelerate for devices, mixed precision and multi-GPU

* Status: Accepted
* Date: 2026-12-12

## Context
v0.3.0 picks CUDA, MPS or CPU itself and trains in float32 on one device. v1.0 needs mixed precision, gradient
accumulation and multi-GPU training, without each becoming custom code to maintain.

## Decision
The training loop uses 🤗 **Accelerate** for device placement, mixed precision (bf16/fp16), gradient accumulation
and distributed training. Single-device runs keep working with no extra configuration.

## Consequences
* One more dependency, from the same ecosystem as transformers and peft, which already depend on it.
* Multi-GPU runs are started with `accelerate launch`.

## Alternatives considered
* **Hand-written `torch.distributed` and `torch.amp`:** more code to maintain and test across platforms.
* **PyTorch Lightning or the transformers `Trainer`:** heavier abstractions that would take over the training loop
  PeftKit wants to keep simple and readable.
