# 0008. Milestone delivery and versioning workflow

* Status: Accepted
* Date: 2026-12-12

## Context
Phase A is a series of milestones (M0–M6). Each needs review before the next builds on it, and users need to know
what each release contains.

## Decision
* Each milestone is developed on its own branch and merged through one pull request after review. Large
  milestones may be split into several pull requests.
* `main` is protected: CI must pass and a review is required before merging.
* Versions follow [Semantic Versioning](https://semver.org/). Milestones M1–M5 end in pre-1.0 minor releases
  (0.4–0.8), and M6 ends in 1.0.0. Before 1.0, breaking changes are allowed in minor releases and are listed in
  the changelog.
* Every user-visible change adds a line to `CHANGELOG.md` under **Unreleased**.
* Releases follow the [release checklist](../release-checklist.md).

## Consequences
Every change is reviewed and traceable to a milestone. Delivery is gated by review time.

## Alternatives considered
* **Committing straight to `main`:** faster, but nothing is reviewed and broken states can reach users.
