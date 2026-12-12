# 0001. Record architecture decisions

* Status: Accepted
* Date: 2026-12-12

## Context
PeftKit is moving from a small project to a general-purpose library that many people will depend on. Decisions
about supported versions, scope and formats will be revisited by contributors who weren't present when they were
made.

## Decision
Significant decisions are recorded as ADRs in `docs/adr/`, following the process in [README.md](README.md).

## Consequences
Decisions and their reasoning are reviewable in pull requests and discoverable later. Writing an ADR adds a small
cost to large changes, which is intended.

## Alternatives considered
* **Decisions only in issues and pull requests:** these are hard to find later and get mixed with implementation
  discussion.
* **A design wiki:** lives outside the repository, so it isn't versioned with the code it describes.
