"""Ablaciones controladas sobre la AlexNet reducida (3 semillas por configuración).

Se parte de una configuración base razonable y se cambia UNA cosa por vez
(recomendación de la clase de regularización: no mover varios HP a la vez).

  A) Regularización: {sin nada, Dropout, BatchNorm, BatchNorm+Dropout}
     x {sin augmentation, con augmentation geo_color}
  B) Data augmentation: {none, flips, geo, geo_color, heavy} con BN+Dropout
  C) Tasa de Dropout: {0.25, 0.5, 0.7} con BN y geo_color

Base: AdamW lr=1e-3, wd=1e-4, batch 32, 128 px, stem AlexNet, width=1, fc=512,
hasta 60 épocas con early stopping (paciencia 20) sobre accuracy de validación.

Uso: python scripts/run_ablations.py  (es re-ejecutable: saltea corridas ya hechas)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_lib import ROOT, cache_size_for, get_data, train  # noqa: E402

EXPERIMENT = "ablations"
SEEDS = [0, 1, 2]
BASE = dict(img_size=128, epochs=60, patience=20, optimizer="adamw", lr=1e-3, weight_decay=1e-4,
            batch_size=32, width=1.0, fc=512, stem="alexnet")

configs = {}
for aug in ("none", "geo_color"):
    configs[f"A_plain_{aug}"] = dict(bn=False, dropout=0.0, aug=aug)
    configs[f"A_dropout_{aug}"] = dict(bn=False, dropout=0.5, aug=aug)
    configs[f"A_bn_{aug}"] = dict(bn=True, dropout=0.0, aug=aug)
    configs[f"A_bn+dropout_{aug}"] = dict(bn=True, dropout=0.5, aug=aug)
for aug in ("none", "flips", "geo", "geo_color", "heavy"):
    configs[f"B_aug_{aug}"] = dict(bn=True, dropout=0.5, aug=aug)
for p in (0.25, 0.7):
    configs[f"C_dropout_{p}"] = dict(bn=True, dropout=p, aug="geo_color")
# D) Inicialización de pesos, SIN BatchNorm (BN normaliza las activaciones y tapa el efecto)
for init in ("xavier", "uniform", "pytorch"):
    configs[f"D_init_{init}"] = dict(bn=False, dropout=0.5, aug="geo_color", init=init, log_hist=True)


def main():
    done = set()
    f = ROOT / "results" / EXPERIMENT / "runs.csv"
    if f.exists():
        done = set(pd.read_csv(f).run)
    data, classes = get_data(128, cache_size_for(128))
    for name, c in configs.items():
        for seed in SEEDS:
            run = f"{name}_s{seed}"
            if run in done:
                continue
            # B_aug_geo_color == A_bn+dropout_geo_color y B_aug_none == A_bn+dropout_none: se reutilizan
            alias = {"B_aug_geo_color": "A_bn+dropout_geo_color", "B_aug_none": "A_bn+dropout_none"}.get(name)
            if alias:
                continue
            s, _ = train({**BASE, **c, "seed": seed, "group": name}, EXPERIMENT, run, data=data,
                         classes=classes, verbose=False)
            print(f"{run:32s} val={s['best_val_acc']:5.1f} test={s['test_acc']:5.1f} "
                  f"train={s['train_acc_at_best']:5.1f} ep={s['best_epoch']:3d} ({s['minutes']:.1f} min)",
                  flush=True)


if __name__ == "__main__":
    main()
