#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONPATH=src

python src/models/barrida_tamanos_completa.py "$@"
