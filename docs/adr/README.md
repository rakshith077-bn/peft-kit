# Architecture Decision Records

An Architecture Decision Record (ADR) captures one significant decision: its context, what was decided, and what
follows from it. ADRs let future contributors see *why* the project is the way it is.

## When to write one
Write one for a change that is hard to reverse or affects users: supported versions, dependencies, public API,
file formats, scope, or release process. Routine fixes and refactors don't need one.

## How
1. Copy [`template.md`](template.md) to `NNNN-short-title.md`, using the next free number.
2. Open a pull request with status **Proposed**. Discussion happens on the pull request.
3. On merge the status becomes **Accepted**. An ADR is never edited after acceptance except to change its status.
   To change a decision, write a new ADR and mark the old one **Superseded by NNNN**.

## Index
| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-supported-stack.md) | Supported Python and library versions | Accepted (amended by 0009) |
| [0003](0003-hugging-face-backbones.md) | Hugging Face image classifiers as backbones | Accepted |
| [0004](0004-single-label-scope.md) | Single-label classification for v1.0 | Accepted |
| [0005](0005-accelerate.md) | Accelerate for devices, mixed precision and multi-GPU | Accepted |
| [0006](0006-yaml-config.md) | YAML run configs validated with pydantic | Accepted |
| [0007](0007-pypi-name.md) | Publish on PyPI as `peftkit` | Accepted |
| [0008](0008-delivery-workflow.md) | Milestone delivery and versioning workflow | Accepted |
| [0009](0009-transformers-5-9-minimum.md) | Require transformers 5.9 or later | Accepted |
