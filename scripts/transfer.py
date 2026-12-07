"""Bonus: transfer learning con modelos preentrenados en ImageNet (torchvision).

Estrategia de fine-tuning (para no "romper" los pesos preentrenados con una
cabeza aleatoria):
  1. `freeze_epochs` épocas entrenando solo la cabeza nueva (backbone congelado).
  2. Después se descongela todo; el backbone usa un LR 10x menor que la cabeza
     (`backbone_lr_mult`=0.1) y warmup + coseno.
Se compara además "feature extraction" (backbone congelado todo el entrenamiento).

Augmentation: "flips" (la mejor en las ablaciones; el jitter de color empeoraba).

Modelos:
  - alexnet (torchvision): la MISMA topología que la red entrenada desde cero,
    para aislar el efecto del preentrenamiento.
  - resnet18 / resnet50: arquitecturas más modernas (conexiones residuales + BN).

Uso: python scripts/transfer.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_lib import ROOT, cache_size_for, get_data, train  # noqa: E402

EXPERIMENT = "transfer"
BASE = dict(img_size=224, aug="flips", optimizer="adamw", lr=1e-3, weight_decay=1e-4,
            batch_size=32, epochs=30, patience=10, freeze_epochs=3, backbone_lr_mult=0.1,
            dropout=0.3, label_smoothing=0.1)

RUNS = [
    # (nombre, cambios, semillas)
    ("alexnet_finetune", dict(pretrained_arch="alexnet", dropout=0.5, lr=5e-4), [0, 1, 2]),
    ("resnet18_featextract", dict(pretrained_arch="resnet18", freeze_epochs=30), [0]),
    ("resnet18_finetune", dict(pretrained_arch="resnet18"), [0, 1, 2]),
    ("resnet50_finetune", dict(pretrained_arch="resnet50"), [0, 1, 2]),
]


def main():
    done = set()
    f = ROOT / "results" / EXPERIMENT / "runs.csv"
    if f.exists():
        done = set(pd.read_csv(f).run)
    data, classes = get_data(224, cache_size_for(224))
    for name, c, seeds in RUNS:
        for seed in seeds:
            run = f"{name}_s{seed}"
            if run in done:
                continue
            s, _ = train({**BASE, **c, "seed": seed, "model": c["pretrained_arch"], "group": name},
                         EXPERIMENT, run, data=data, classes=classes, verbose=True, save_model=True)
            print(f"==> {run:28s} val={s['best_val_acc']:5.1f} test={s['test_acc']:5.1f} "
                  f"train={s['train_acc_at_best']:5.1f} ep={s['best_epoch']:3d} ({s['minutes']:.1f} min)",
                  flush=True)


if __name__ == "__main__":
    main()
