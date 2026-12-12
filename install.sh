#!/usr/bin/env bash
# Install PeftKit from this checkout into the active Python environment, with development tools.
# Contributors using uv can instead run `uv sync --extra dev`, which installs the exact versions in uv.lock.
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
    echo "Warning: no virtual environment is active; packages will be installed into $(command -v python)."
    read -r -p "Continue? [y/N] " reply
    [[ "$reply" =~ ^[Yy]$ ]] || exit 1
fi

echo "Installing PeftKit and its dependencies..."
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

echo
echo "Done. Run 'peftkit --help' to get started."
