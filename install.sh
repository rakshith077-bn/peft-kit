#!/usr/bin/env bash
# Install PeftKit with its pinned dependencies into the active Python environment.
set -euo pipefail

cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
    echo "Warning: no virtual environment is active; packages will be installed into $(command -v python)."
    read -r -p "Continue? [y/N] " reply
    [[ "$reply" =~ ^[Yy]$ ]] || exit 1
fi

echo "Installing PeftKit and its dependencies..."
python -m pip install --upgrade pip
# Pinned versions first, then the package itself (editable, with development tools).
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"

echo
echo "Done. Run 'peftkit --help' to get started."
