#!/usr/bin/env bash
# Corre todo el pipeline en orden (cada paso es re-ejecutable y saltea lo ya hecho).
# Uso: bash scripts/run_all.sh  [PYTHON=/ruta/a/python]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONWARNINGS=ignore
$PY scripts/dedup_split.py      # duplicados + nuevo split (~1 min)
$PY scripts/run_ablations.py    # regularización / augmentation / dropout / init (~45 min en 4 CPUs)
$PY scripts/transfer.py         # bonus transfer learning (~40 min)
$PY scripts/hp_search.py 50     # búsqueda de HP con Optuna (~2 h)
$PY scripts/final_eval.py       # top-5 x 3 semillas + evaluación en test (~40 min)
