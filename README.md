# skin-dataset-classification  

Para generar el entorno

``` 
conda create -n {env}  
conda activate {env}  
conda install -c conda-forge python==3.12.3  
pip install -r requirements.txt  
``` 

## TP CNN: clasificación de lesiones con una AlexNet

El resumen de lo que se probó y lo que se vio está en **[RESUMEN.md](RESUMEN.md)**. Las respuestas a las preguntas están en [TP-skin.md](TP-skin.md).

### Estructura

| Archivo | Qué hace |
|---|---|
| `scripts/dedup_split.py` | Detecta imágenes duplicadas (MD5 + SIFT/RANSAC), saca las copias, agrupa las fotos de una misma lesión y re-splitea 70/15/15 estratificado por clase (`StratifiedGroupKFold`). Genera `splits/split_dedup.csv` y `data/Split_dedup/`. |
| `cnn_lib.py` | Datos, augmentations (Albumentations), AlexNet reducida (`AlexNetSmall`), modelos preentrenados, loop de entrenamiento con early stopping y logging (TensorBoard + MLflow + CSV). |
| `scripts/run_ablations.py` | Ablaciones de Dropout / BatchNorm / data augmentation / inicialización (3 semillas c/u). |
| `scripts/hp_search.py` | Búsqueda de hiperparámetros con Optuna (TPE, 50 trials). |
| `scripts/transfer.py` | Bonus: transfer learning (AlexNet, ResNet18, ResNet50 de ImageNet). |
| `scripts/final_eval.py` | Re-entrena el top 5 de la búsqueda con 3 semillas, elige por val y recién ahí evalúa en test (más TTA y ensemble). |
| `4_Duplicados_y_split.ipynb` | Análisis de duplicados y del nuevo split. |
| `5_CNN_AlexNet.ipynb` | Análisis de todos los experimentos (tablas, curvas, matrices de confusión). |

### Cómo correrlo

Hace falta el dataset original en `data/Split_smol/{train,val}/<clase>/`. Después:

```
pip install -r requirements.txt
bash scripts/run_all.sh
```

`run_all.sh` corre todo en orden: dedup, ablaciones, transfer, búsqueda de HP y evaluación final. En CPU tarda unas 4 h; cada script se puede correr por separado y retoma los runs que ya estén hechos.

### Logs de los experimentos

- `results/<experimento>/runs.csv`: una fila por run, con **todos los hiperparámetros** y las métricas (mejor val acc, época, train acc, test acc).
- `results/<experimento>/history.csv`: curvas por época (loss/acc de train y val, LR).
- `results/hp_search/optuna.db` y `optuna_trials.csv`: el estudio de Optuna.
- `results/final/`: resultado final (`summary.json`), matrices de confusión y classification reports.
- `runs/`: logs de TensorBoard (escalares, HParams e histogramas de pesos). Para verlos: `tensorboard --logdir runs`.
- `mlruns/`: lo mismo en MLflow (`mlflow ui`). No se sube al repo porque guarda rutas absolutas; se regenera al correr los scripts.
- `logs/*.log`: salida de consola de cada etapa.
- Los pesos entrenados (`models/`) no se suben por tamaño (≈ 1.4 GB); se regeneran con los scripts.
