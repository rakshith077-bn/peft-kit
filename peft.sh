#!/bin/bash
set -e

echo "Installing PeftKit and its dependencies..."
echo

python -m pip install --upgrade pip
# Pinned versions first, then the package itself (editable, with test tools).
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"

echo
echo "Dependencies installed successfully."
echo
python -m peftkit
