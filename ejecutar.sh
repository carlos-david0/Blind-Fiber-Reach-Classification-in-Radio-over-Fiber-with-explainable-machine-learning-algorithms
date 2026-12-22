#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONPATH=src

# Uso:
#   ./ejecutar.sh                  -> Archiva corridas previas en results/backups/,
#                                     ejecuta barrida completa (todos los selectores,
#                                     distancia combinada + por fuente conocida [C-1],
#                                     umbrales de correlación [C-2]), comparativas [C-3]
#                                     y figuras del artículo [V-1].
#   ./ejecutar.sh --resume [...]   -> Reanuda sin archivar results/nested_cv/selector_*.
#   Cualquier otro argumento se reenvía a barrida_tamanos_completa.py
#   (p. ej. --force-extraction, --windows 1024,4096).

RESUME=0
FORWARD_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--resume" ]]; then
        RESUME=1
    else
        FORWARD_ARGS+=("$arg")
    fi
done

echo "[1/5] Verificando pruebas unitarias..."
python -m unittest discover -s tests

if [[ "$RESUME" -eq 0 ]]; then
    BACKUP_DIR="results/backups/nested_cv_$(date +%Y%m%d_%H%M%S)"
    MOVED=0
    for item in results/nested_cv/selector_* results/nested_cv/correlacion_umbrales_*.csv results/nested_cv/ranking_consenso_*.csv results/nested_cv/acuerdo_shap_permutation_*.csv results/nested_cv/comparacion_*.csv; do
        if [[ -e "$item" ]]; then
            if [[ "$MOVED" -eq 0 ]]; then
                mkdir -p "$BACKUP_DIR"
                MOVED=1
            fi
            mv "$item" "$BACKUP_DIR/"
        fi
    done
    if [[ "$MOVED" -eq 1 ]]; then
        echo "[2/5] Resultados previos archivados en $BACKUP_DIR (ejecución desde 0)."
    else
        echo "[2/5] Sin resultados previos que archivar; iniciando desde 0."
    fi
else
    echo "[2/5] Modo --resume: conservando checkpoints existentes."
fi

echo "[3/5] Ejecutando barrida completa (selectores=all, distancia=combined+per_source)..."
python src/entrenamiento/barrida_tamanos_completa.py \
    --selector all \
    --distance-source-mode both \
    "${FORWARD_ARGS[@]}"

echo "[4/5] Agregando comparativas de selectores e interpretabilidad separada [C-3]..."
python src/comparativas/comparar_selectores.py --skip-report

echo "[5/5] Generando figuras vectoriales PDF del artículo (incluye [V-1])..."
python src/visualizacion/generar_figuras_articulo.py

echo "Pipeline completo finalizado."
