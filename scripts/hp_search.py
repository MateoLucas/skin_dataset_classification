"""Búsqueda de hiperparámetros de la AlexNet reducida con Optuna (TPE).

- Los primeros 15 trials son aleatorios (exploración) y después TPE propone
  configuraciones cerca de las que mejor funcionaron (optimización bayesiana,
  como recomienda la clase en vez de grid search).
- Objetivo: maximizar la accuracy de VALIDACIÓN (el test no se mira para elegir).
- Cada trial queda logueado en results/hp_search/runs.csv (HP + métricas),
  results/hp_search/history.csv (curvas por época), TensorBoard (runs/hp_search)
  y MLflow (mlruns/). El estudio de Optuna se guarda en results/hp_search/optuna.db
  (se puede retomar).

Uso: python scripts/hp_search.py [n_trials]
"""
import sys
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_lib import ROOT, cache_size_for, get_data, train  # noqa: E402

EXPERIMENT = "hp_search"
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
_DATA = {}


def data_for(size):
    if size not in _DATA:
        _DATA[size] = get_data(size, cache_size_for(size))
    return _DATA[size]


def objective(trial: optuna.Trial):
    opt = trial.suggest_categorical("optimizer", ["adamw", "sgd"])
    if opt == "adamw":
        lr = trial.suggest_float("lr_adamw", 1e-4, 3e-3, log=True)
        wd = trial.suggest_float("wd_adamw", 1e-5, 5e-2, log=True)
    else:
        lr = trial.suggest_float("lr_sgd", 3e-3, 1e-1, log=True)
        wd = trial.suggest_float("wd_sgd", 1e-5, 1e-3, log=True)
    cfg = dict(
        optimizer=opt, lr=lr, weight_decay=wd,
        img_size=trial.suggest_categorical("img_size", [96, 128, 160]),
        stem=trial.suggest_categorical("stem", ["alexnet", "fine"]),
        width=trial.suggest_categorical("width", [0.5, 0.75, 1.0]),
        fc=trial.suggest_categorical("fc", [256, 512, 1024]),
        bn=trial.suggest_categorical("bn", [True, False]),
        dropout=trial.suggest_float("dropout", 0.0, 0.7, step=0.1),
        conv_dropout=trial.suggest_categorical("conv_dropout", [0.0, 0.1, 0.2]),
        aug=trial.suggest_categorical("aug", ["flips", "geo", "geo_color", "heavy"]),
        batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
        label_smoothing=trial.suggest_categorical("label_smoothing", [0.0, 0.1]),
        epochs=80, patience=20, seed=0,
    )
    data, classes = data_for(cfg["img_size"])
    s, _ = train(cfg, EXPERIMENT, f"trial_{trial.number:03d}", data=data, classes=classes, verbose=False)
    for k in ("test_acc", "best_epoch", "train_acc_at_best", "minutes"):
        trial.set_user_attr(k, s[k])
    print(f"trial {trial.number:3d}  val={s['best_val_acc']:5.1f}  test={s['test_acc']:5.1f}  "
          f"train={s['train_acc_at_best']:5.1f}  ep={s['best_epoch']:3d}  {s['minutes']:.1f}min  {cfg}", flush=True)
    return s["best_val_acc"]


def main():
    out = ROOT / "results" / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=EXPERIMENT, direction="maximize", load_if_exists=True,
        storage=f"sqlite:///{out / 'optuna.db'}",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=15, multivariate=True),
    )
    remaining = N_TRIALS - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    df = study.trials_dataframe()
    df.to_csv(out / "optuna_trials.csv", index=False)
    print("\nMejor trial:", study.best_trial.number, study.best_value, study.best_params)


if __name__ == "__main__":
    main()
