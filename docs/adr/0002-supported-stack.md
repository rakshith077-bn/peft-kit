# 0002. Supported Python and library versions

* Status: Accepted; transformers lower bound amended by [0009](0009-transformers-5-9-minimum.md)
* Date: 2026-12-12

## Context
v0.3.0 pins torch 2.5.1 and transformers 4.46.3 (late 2024) and supports Python 3.10–3.12. Upstream has since
moved on: torch 2.15, transformers 5.27 and peft 0.22 all require Python 3.11 or newer. transformers 5 also renamed
ViT's internal modules, so PeftKit's hard-coded LoRA targets match nothing and 28 of 52 tests fail on the current
stack (see the [roadmap](../roadmap.md#12-critical-finding-broken-on-the-current-ecosystem)). Supporting both
transformers 4 and 5 would mean maintaining two sets of module names and APIs, for a version line upstream has
left behind.

## Decision
* Python **3.11, 3.12 and 3.13**, plus 3.14 once all dependencies ship wheels for it.
* **torch ≥ 2.6**, **transformers ≥ 5.0, < 6**, **peft ≥ 0.22**.
* `pyproject.toml` declares compatible *ranges*. Exact versions used for development and CI live in a `uv.lock`
  lockfile.
* A nightly CI job installs the latest releases, so upstream breakage is found before users find it.

## Consequences
* Users on Python 3.10 or transformers 4 must stay on PeftKit 0.3.x.
* The module-name breakage is fixed by detecting LoRA targets from the model (M1), not by pinning.
* Dropping a Python version follows the maintenance policy in the roadmap.

## Alternatives considered
* **Keep the old pins:** this leaves users on 2-year-old libraries and conflicts with anything else they install.
* **Support transformers 4 and 5:** doubles the compatibility surface for a legacy line.
