# Contributing to PeftKit

Thank you for your interest in contributing to PeftKit! This document describes how to set up the project and
submit changes.

## Getting started

1. Read the [README](../README.md) and get PeftKit running locally.
2. Install the development tools. With [uv](https://docs.astral.sh/uv/), `uv sync --extra dev` installs the exact
   versions CI uses (from `uv.lock`). With pip, use `pip install -e ".[dev]"`. Then run `pre-commit install`.
3. Make sure the test suite passes: `pytest` (`uv run pytest` with uv).
4. Try `peftkit train` on a small labelled dataset. [TF Flowers](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)
   works out of the box. Training needs at least 2 class folders; see the README for the layout.

PeftKit is not tied to a particular kind of image. If you run into problems with your dataset, please open an
issue describing it.

If you have compared PeftKit across several datasets, you are welcome to add a `docs/datasets.md` that describes
the datasets used and the results on each.

## How the project is run

* **Direction:** the [roadmap](roadmap.md) lists the current phase, its milestones and their deliverables. Work that
  fits a milestone is the most likely to be merged quickly.
* **Decisions:** changes that are hard to reverse or that affect users (supported versions, dependencies, public
  API, file formats, scope) need an [Architecture Decision Record](adr/README.md) in the same pull request.
* **Versioning:** [Semantic Versioning](https://semver.org/). Add a line describing each user-visible change to
  `CHANGELOG.md` under **Unreleased**.
* **Releases:** follow the [release checklist](release-checklist.md).
* **Security:** report vulnerabilities privately as described in [SECURITY.md](../SECURITY.md), not in public
  issues.

## Submitting changes

1. Fork the repository and create a branch with a descriptive name (for example `fix-exif-rotation`).
2. Make your changes, and add or update tests where it makes sense.
3. Check that `pytest`, `ruff check .` and `ruff format --check .` all pass. CI runs the same checks, plus the tests
   on Linux, macOS and Windows. If you change dependencies in `pyproject.toml`, run `uv lock` and commit
   `uv.lock`.
4. Commit with clear, concise messages, then push the branch to your fork.
5. Open a pull request with a clear title and a short description of what changed and why.

Bug reports, suggestions, new features and documentation improvements are all appreciated.

## Reporting bugs

Open an issue with a clear description of the bug, the steps to reproduce it, and what you expected to happen.
Include your OS, Python version and the full error output, plus screenshots where they help.

## Proposing features

Open an issue that explains the feature, gives a use case, and outlines how it could fit into the existing
structure. Discussing larger changes before writing code saves everyone time.

## Code of conduct

This project follows the [Contributor Covenant](../CODE_OF_CONDUCT.md). Please be respectful and collaborative in
all interactions.
