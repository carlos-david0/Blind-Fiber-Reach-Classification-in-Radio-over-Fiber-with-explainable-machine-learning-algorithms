#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONPATH=src

python src/entrenamiento/barrida_tamanos_completa.py "$@"
