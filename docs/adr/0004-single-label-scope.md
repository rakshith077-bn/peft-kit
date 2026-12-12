# 0004. Single-label classification for v1.0

* Status: Accepted
* Date: 2026-12-12

## Context
Vision tasks include single-label and multi-label classification, regression, detection and segmentation. Each
needs different losses, metrics, data formats and evaluation.

## Decision
v1.0 supports **single-label image classification**. Multi-label classification is a stretch goal in milestone
M3; if it isn't ready, it moves to a later minor release. Detection and segmentation are out of scope.

## Consequences
A smaller, better-tested surface for v1.0. The data, training and evaluation code is written so a task type can
be added later without breaking changes.

## Alternatives considered
* **Several task types in v1.0:** delays a stable release and spreads testing thin.
