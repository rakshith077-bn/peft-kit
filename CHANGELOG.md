# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Project roadmap for Phase A (v1.0), with research-spike findings, requirements and milestones
  (`docs/roadmap.md`).
- Architecture Decision Records (`docs/adr/`) for the supported stack, backbones, scope, Accelerate, YAML configs,
  the PyPI name and the delivery workflow.
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CODEOWNERS`, label definitions, a release checklist and recommended
  repository settings.

## [0.3.0]

### Changed
- **Breaking:** the `peftkit-train`, `peftkit-predict` and `peftkit-extract` commands are replaced by a single
  `peftkit` command with `train`, `predict` and `extract` subcommands. `peftkit --version` prints the version.
- **Breaking:** `extract` now writes `scores.csv` by default, with one column per class name and the image's class
  name in the `label` column. `feature_extraction.extract_features` is now `extract.extract_scores`.
- Modules renamed: `load_dataset` → `data` (now also holds `load_data` and `split_indices`), `utilities` →
  `transforms` (`transformations` → `eval_transform`, `train_transformations` → `train_transform`),
  `feature_extraction` → `extract`.
- `peft.sh` renamed to `install.sh`; it now warns before installing outside a virtual environment.
- Supported Python versions are now declared as 3.10–3.12 and tested in CI.
- `load_data` defaults to `num_workers=2`, matching the CLI.

### Added
- GitHub Actions CI (ruff + pytest on Python 3.10–3.12), ruff configuration and pre-commit hooks.
- Type hints on the public API.
- Issue and pull request templates.

### Removed
- The ASCII-art banner and the `pyfiglet` dependency.
- `docs/target_modules.txt`; the reasoning behind the LoRA target modules is now a comment in `model.py`.
- `sample_data/` from the repository (unlabelled images that could not be used for training).

### Fixed
- `typing_extensions` was imported without being a declared dependency.
- `--top-k` now rejects values below 1.

## [0.2.0]

- Restructured as an installable package, fixed pipeline bugs, and added `predict` and a test suite.
