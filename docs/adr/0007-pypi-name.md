# 0007. Publish on PyPI as `peftkit`

* Status: Accepted
* Date: 2026-12-12

## Context
PeftKit can only be installed by cloning the repository. At the time of the spike, both `peftkit` and `peft-kit`
were unregistered on PyPI.

## Decision
The package is published as **`peftkit`**, matching the import name and the command. Releases are uploaded from
GitHub Actions using PyPI trusted publishing, so no API tokens are stored. The name is registered with the first
pre-release.

## Consequences
`pip install peftkit` becomes the main installation path. A PyPI account and a trusted-publisher entry for this
repository are needed before the first release.

## Alternatives considered
* **`peft-kit`:** pip treats it as the same name, but the hyphen differs from the import name and may confuse
  users.
