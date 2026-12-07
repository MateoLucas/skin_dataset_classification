# Resumen: clasificación de lesiones dermatológicas con CNNs

9 clases, ~850 imágenes. Todo corre en CPU. El detalle está en `4_Duplicados_y_split.ipynb` y `5_CNN_AlexNet.ipynb`, y los logs con todos los HP en `results/` y `runs/` (TensorBoard).

## 1. Dataset: duplicados y nuevo split

- Las copias se detectaron por **MD5** (copia exacta) y con **SIFT + RANSAC** (la misma foto reescalada o recortada, u otra foto de la misma lesión). Con pHash y con embeddings de una CNN aparecían falsos positivos (lesiones distintas, incluso de distinta clase), así que esos métodos se descartaron.
- Se sacaron **35 copias, 33 de ellas en val**. El **100% del val de Atopic Dermatitis y el 60% del de Tinea eran copias de imágenes de train**: las accuracies de val de los TPs anteriores estaban infladas.
- Otros 35 pares eran fotos distintas de la **misma lesión**. Se agruparon para que cada lesión quede en un solo split.
- Nuevo split 70/15/15 **estratificado por clase y agrupado por lesión** (`StratifiedGroupKFold`): 601 / 121 / 121 imágenes. El test se miró solo al final.

## 2. Modelo y protocolo

- `AlexNetSmall`: la topología de AlexNet (5 conv con stem 11×11/4, 3 max-pool solapados, 2 densas + Dropout) con menos filtros y entrada de 128 px, y BatchNorm opcional después de cada conv. Tiene 3.9 M de parámetros, contra 61 M de la original.
- AdamW, warmup + coseno, early stopping por val acc (paciencia 20), bf16 en CPU.
- Cada variante se corrió con **3 semillas**. Con 121 imágenes de val, 1 imagen equivale a 0.8 pp y el desvío entre semillas es de 1–2 pp, así que una sola corrida no alcanza para comparar.

## 3. Ablaciones (media de 3 semillas)

| Variante | Val | Test | Train |
|---|---|---|---|
| Sin regularizar, sin augmentation | 69.4 | 69.1 | 99.9 |
| Dropout 0.5 | 69.4 | 66.4 | 88.3 |
| BatchNorm | 70.2 | 65.6 | 96.9 |
| BN + Dropout | 71.1 | 66.7 | 86.9 |
| BN + Dropout + aug `geo_color` (recortes, rotación libre, jitter de color) | 71.3 | 67.2 | 73.7 |
| BN + Dropout + aug `geo` (sin color) | 75.2 | 67.8 | 84.1 |
| **BN + Dropout + aug `flips` (flips + rotaciones de 90°)** | **76.0** | **72.5** | 90.9 |
| BN + Dropout + aug `heavy` (+ blur, ruido, CoarseDropout) | 70.8 | 63.9 | 64.5 |

- **La augmentation fue la palanca más grande, pero solo la suave.** Flips y rotaciones de 90° no cambian la clase. El jitter de color empeoró los resultados (en dermatoscopía el color es diagnóstico) y `heavy` llevó a underfitting.
- **BatchNorm** acelera mucho la convergencia: la loss de train baja de 1.0 en la 2ª época, contra la 7ª sin BN. En val aporta poco.
- **Dropout**: 0.25–0.5 en las densas. Con 0.7 hay underfitting.
- **Inicialización** (sin BN): Kaiming arranca más rápido, Xavier y el default de PyTorch más lento. En el resultado final las diferencias fueron de pocos pp y no hubo NaNs.
- El test quedó sistemáticamente 3–8 pp por debajo del val, porque elegir el mejor epoch y la mejor configuración por val sobreestima.

## 4. Búsqueda de hiperparámetros

Optuna con TPE: 50 trials (los primeros 15 aleatorios), maximizando la accuracy de val. Se buscaron 13 HP: optimizador (AdamW/SGD), LR, weight decay, tamaño de entrada, stem, ancho, unidades densas, BN, Dropout, Dropout2d, augmentation, batch size y label smoothing. Tomó 1.6 h.

- **TPE sirvió:** los trials aleatorios promediaron 54.5% de val y los guiados por TPE 75.6%. El mejor trial llegó a 81.0% de val, contra 76.0% de la mejor ablación.
- **Los 11 mejores trials (≥ 78.5% de val) usan todos:** BN, AdamW con LR 4e-4–1.3e-3, label smoothing 0.1, ancho completo y el **stem `fine`** (conv1 de 5×5/2 en vez de 11×11/4). Con imágenes de 96–160 px, el stem original de AlexNet pierde demasiado detalle en la primera capa. Casi todos usan además augmentation suave y nada de Dropout2d en las convs.
- **Inestabilidad:** 5 trials divergieron a NaN, y los 5 fueron **SGD con LR ≥ 0.03 y sin BN**. Con BN, SGD aguantó LR 0.093.
- Entre los trials que funcionaron, la correlación val/test es de 0.82: el mejor de val no es necesariamente el mejor de test.

## 5. Resultado final

Las 5 mejores configuraciones de la búsqueda se re-entrenaron con 3 semillas. Se eligió la de mayor val **promedio** y recién ahí se miró test.

**Modelo elegido (`trial_029`):** AdamW (LR 1.3e-3, wd 1.8e-4), 128 px, stem `fine`, BN, sin Dropout, aug `flips`, batch 16 y label smoothing 0.1. Tiene 3.1 M de parámetros.

| | Val | Test |
|---|---|---|
| Media de 3 semillas | 79.3 ± 0.8 | **72.7 ± 4.4** (71.1 / 77.7 / 69.4) |
| Ensemble de las 3 semillas | – | 73.6 |
| Ensemble + TTA (8 flips/rotaciones) | – | 71.1 |

- Los dos primeros de la búsqueda (81.0% con una semilla) bajaron a 76.9% y 78.8% con 3 semillas: el máximo de la búsqueda estaba inflado.
- **El test quedó igual que el de la mejor ablación** (72.5%), aunque el val subió 3 pp. Una vez que hay BN y augmentation suave, el resto de los HP casi no mueve el resultado real.
- La TTA no ayudó, porque el modelo ya es casi invariante a flips y rotaciones de 90°.
- **Error principal: Actinic keratosis → SCC** (8 de 14). La queratosis actínica es precursora del carcinoma escamoso y se ven parecidas. Le siguen nevus ↔ melanoma.

## 6. Bonus: transfer learning (ImageNet, 224 px)

Fine-tuning en dos fases: 3 épocas solo la cabeza y después todo, con el LR del backbone 10× menor.

| Modelo | Val | Test (media 3 semillas) |
|---|---|---|
| AlexNetSmall desde cero (final) | 79.3 | 72.7 |
| AlexNet preentrenada (misma topología) | 82.4 | 75.5 |
| ResNet18, feature extraction (backbone congelado) | 81.8 | 70.2 (1 semilla) |
| ResNet18, fine-tuning | 86.5 | 80.4 |
| **ResNet50, fine-tuning** | **87.3** | **80.7** (ensemble: **83.5**) |

- Preentrenar la misma AlexNet suma +3 pp en test. Pasar a ResNet suma +8 pp sobre la mejor red desde cero, y llega al mejor epoch en 16–19 épocas en vez de 50–70.
- Hace falta hacer fine-tuning: con el backbone congelado, ResNet18 pierde 10 pp en test.
- La confusión AK ↔ SCC persiste (9 de 14), así que está en los datos y no en el modelo.

## 7. Conclusiones

1. **Lo más importante fue limpiar el dataset.** El val original tenía copias de train, así que los números anteriores estaban inflados.
2. **AlexNet desde cero: ≈ 73% de test.** Lo que más ayudó fue la augmentation suave y BatchNorm. Dropout, inicialización y el resto de los HP mueven 1–3 pp, que es el ruido entre semillas.
3. **Augmentation agresiva o de color empeora:** el color es información diagnóstica.
4. **BatchNorm** acelera la convergencia y permite LRs altos; los únicos NaN fueron sin BN.
5. **Con 121 imágenes de val, diferencias < 2–3 pp no son significativas.** Hay que promediar semillas para elegir, y el máximo de una búsqueda de HP sobreestima.
6. **Transfer learning es la mejor opción** con ~600 imágenes: ResNet50 llega a 80.7% de test (83.5% en ensemble), contra 73% desde cero.
7. **Ojo con el sesgo de fuente:** Atopic Dermatitis y Tinea son fotos clínicas chicas y el resto dermatoscopía. El modelo puede usar eso como atajo.
