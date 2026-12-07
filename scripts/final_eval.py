"""Selección final y evaluación en TEST.

1. Toma las 5 mejores configuraciones de la búsqueda de HP (por accuracy de val)
   y las re-entrena con 3 semillas (0, 1, 2). Con 121 imágenes de val, 1 imagen
   = 0.8 pp, así que el "mejor trial" de la búsqueda tiene bastante de suerte:
   promediar semillas reduce ese ruido de selección.
2. Elige la configuración con mayor accuracy de val PROMEDIO.
3. Recién ahí mira el test, para:
   - cada semilla sola,
   - cada semilla con TTA (promedio de las 8 variantes flip/rotación 90°),
   - ensemble de las 3 semillas (promedio de probabilidades), con y sin TTA.
   Lo mismo para el mejor modelo de transfer learning (resnet/alexnet preentrenados).
4. Guarda matriz de confusión y classification report del mejor AlexNet y del
   mejor modelo de transfer learning en results/final/.

Uso: python scripts/final_eval.py
"""
import ast
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_lib import (ROOT, AlexNetSmall, ArrayDataset, build_pretrained, build_transforms,  # noqa: E402
                     cache_size_for, get_data, predict, train)

OUT = ROOT / "results" / "final"
HP_KEYS = ["optimizer", "lr", "weight_decay", "img_size", "stem", "width", "fc", "bn", "dropout",
           "conv_dropout", "aug", "batch_size", "label_smoothing", "epochs", "patience"]
TOPK = 5
SEEDS = [0, 1, 2]


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    if cfg.get("pretrained_arch"):
        m, _ = build_pretrained(cfg["pretrained_arch"], len(ck["classes"]), cfg["dropout"])
    else:
        m = AlexNetSmall(len(ck["classes"]), cfg["width"], cfg["fc"], cfg["bn"], cfg["dropout"],
                         cfg["conv_dropout"], cfg["stem"], init=cfg.get("init", "kaiming"))
    m.load_state_dict(ck["state_dict"])
    return m.to(memory_format=torch.channels_last).eval(), cfg, ck["classes"]


def evaluate_group(paths, name):
    """Accuracy de test por semilla, con TTA y en ensemble."""
    probs, probs_tta, rows = [], [], []
    for p in paths:
        m, cfg, classes = load_model(p)
        data, _ = get_data(cfg["img_size"], cache_size_for(cfg["img_size"]))
        _, eval_tf = build_transforms("none", cfg["img_size"])
        dl = DataLoader(ArrayDataset(*data["test"], eval_tf), batch_size=64)
        lo, y = predict(m, dl, tta=False)
        lt, _ = predict(m, dl, tta=True)
        probs.append(torch.softmax(lo, 1))
        probs_tta.append(torch.exp(lt))
        rows.append(dict(model=Path(p).stem, test_acc=100 * (lo.argmax(1) == y).float().mean().item(),
                         test_acc_tta=100 * (lt.argmax(1) == y).float().mean().item()))
    ens = torch.stack(probs).mean(0)
    ens_tta = torch.stack(probs_tta).mean(0)
    res = dict(
        name=name,
        per_seed=rows,
        mean_test_acc=float(np.mean([r["test_acc"] for r in rows])),
        std_test_acc=float(np.std([r["test_acc"] for r in rows], ddof=1)),  # desvío muestral, como pandas
        mean_test_acc_tta=float(np.mean([r["test_acc_tta"] for r in rows])),
        ensemble_test_acc=100 * (ens.argmax(1) == y).float().mean().item(),
        ensemble_tta_test_acc=100 * (ens_tta.argmax(1) == y).float().mean().item(),
    )
    return res, ens_tta.argmax(1).numpy(), y.numpy(), classes


def save_report(pred, y, classes, name):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    short = [c.replace("Tinea Ringworm Candidiasis", "Tinea").replace("Squamous cell carcinoma", "SCC")
             .replace("Melanocytic nevus", "Nevus") for c in classes]
    ConfusionMatrixDisplay(cm, display_labels=short).plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    acc = 100 * (pred == y).mean()
    ax.set_title(f"{name} — test (n={len(y)}), acc={acc:.1f}%")
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{name}.png", dpi=110)
    plt.close(fig)
    rep = classification_report(y, pred, target_names=classes, digits=3)
    (OUT / f"classification_report_{name}.txt").write_text(rep)
    print(rep)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hp = pd.read_csv(ROOT / "results" / "hp_search" / "runs.csv")
    top = hp.sort_values(["best_val_acc", "best_val_loss"], ascending=[False, True]).head(TOPK)
    print("Top configs de la búsqueda:\n", top[["run", "best_val_acc", "test_acc"] + HP_KEYS].to_string())

    done = set()
    f = ROOT / "results" / "final_topk" / "runs.csv"
    if f.exists():
        done = set(pd.read_csv(f).run)
    for _, r in top.iterrows():
        cfg = {k: r[k] for k in HP_KEYS}
        cfg = {k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()}
        for seed in SEEDS:
            run = f"{r.run}_s{seed}"
            if run in done:
                continue
            s, _ = train({**cfg, "seed": seed, "group": r.run}, "final_topk", run, verbose=False, save_model=True)
            print(f"{run}: val={s['best_val_acc']:.1f} test={s['test_acc']:.1f}", flush=True)

    fk = pd.read_csv(f)
    agg = (fk.groupby("group").agg(val_mean=("best_val_acc", "mean"), val_std=("best_val_acc", "std"),
                                   test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
                                   train_mean=("train_acc_at_best", "mean"))
           .sort_values("val_mean", ascending=False))
    agg.to_csv(OUT / "topk_seeds.csv")
    print("\nTop-k con 3 semillas:\n", agg.round(2).to_string())
    best_group = agg.index[0]
    models = sorted((ROOT / "models").glob(f"final_topk__{best_group}_s*.pt"))
    res_cnn, pred, y, classes = evaluate_group(models, f"alexnet_{best_group}")
    res_cnn["config"] = {k: (v.item() if hasattr(v, "item") else v)
                         for k, v in fk[fk.group == best_group].iloc[0][HP_KEYS].items()}
    save_report(pred, y, classes, "alexnet_best")

    # mejor transfer learning (por val promedio)
    tr = pd.read_csv(ROOT / "results" / "transfer" / "runs.csv")
    tagg = tr.groupby("group").agg(val_mean=("best_val_acc", "mean"), test_mean=("test_acc", "mean"),
                                   n=("run", "count")).sort_values("val_mean", ascending=False)
    print("\nTransfer:\n", tagg.round(2).to_string())
    tbest = tagg.index[0]
    tmodels = sorted((ROOT / "models").glob(f"transfer__{tbest}_s*.pt"))
    res_tr, pred_t, y_t, _ = evaluate_group(tmodels, tbest)
    save_report(pred_t, y_t, classes, "transfer_best")

    summary = dict(alexnet=res_cnn, transfer=res_tr)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
