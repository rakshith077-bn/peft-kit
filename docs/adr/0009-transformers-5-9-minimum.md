# 0009. Require transformers 5.9 or later

* Status: Accepted
* Date: 2026-12-13
* Amends: [0002](0002-supported-stack.md) (the transformers lower bound)

## Context
A saved PeftKit model stores only its LoRA weights, each keyed by the name of the layer it attaches to (for
example `…attention.q_proj.lora_A`). Loading matches those names against the base model's layers.

transformers **5.9.0** renamed the attention layers of ViT and related models: `attention.query` /
`attention.value` became `attention.q_proj` / `attention.v_proj`. We found this by bisecting the 5.x releases;
5.8.0 is the last release with the old names. A model saved on transformers 5.0–5.8 therefore fails to load on
5.9 or later, and the reverse. ADR 0002 allowed `transformers>=5.0`, so two PeftKit 0.4 users could produce
models the other can't load.

## Decision
Require **`transformers>=5.9,<6`**. Every model saved by PeftKit 0.4 or later uses the new layer names, and loads
for every user of a supported version.

Automatic translation of old layer names on load (option "c") is **kept in reserve**. It would let models saved by
PeftKit 0.3 (transformers 4) load again. We'll implement it if users ask for it, as a separate change with its own
ADR.

## Consequences
* Users on transformers 5.0–5.8 must upgrade. 5.9 is 18 releases older than the newest at the time of writing, so
  a fresh install is unaffected.
* Models saved with PeftKit 0.3 can't be loaded and must be retrained. The load error explains why.
* `detect_target_modules` still recognises `query`/`value`, because other architectures (supported from M2) may
  still use them.
* CI's lowest-versions job tests transformers 5.9.0.

## Alternatives considered
* **Keep `>=5.0` and rely on the load error (option "b"):** models can't be shared across the 5.9 boundary, and
  users only find out when loading fails.
* **Translate layer names on load (option "c"):** the most compatible option, but it's custom code to maintain for
  every rename in every architecture. Kept in reserve, as described above.
