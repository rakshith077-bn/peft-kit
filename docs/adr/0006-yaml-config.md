# 0006. YAML run configs validated with pydantic

* Status: Accepted
* Date: 2026-12-12

## Context
Training options are currently only CLI flags, so a run can't be reproduced or shared without retyping the
command. The option count will grow with backbones, PEFT methods and training features.

## Decision
* A run can be described by a YAML file: `peftkit train --config run.yaml`.
* The file is validated by a **pydantic** model, so errors name the bad field.
* CLI flags override values from the file.
* The fully resolved config is saved with every trained model.

## Consequences
Runs become reproducible and shareable, and one schema documents every option. CLI flags and the config schema
must be kept in sync, and tests will enforce that.

## Alternatives considered
* **Hydra or OmegaConf:** powerful, but heavyweight for a CLI tool and unfamiliar to many users.
* **TOML or JSON:** less common for ML run configs, and JSON doesn't allow comments.
