"""Detección de duplicados y re-split estratificado del dataset (data/Split_smol).

Qué hace
--------
1. Junta train + val del split original (878 imágenes, 9 clases).
2. Detecta tres tipos de relación entre pares de imágenes:
   a) COPIA EXACTA: mismo MD5 de los bytes.                      -> se elimina la copia
   b) COPIA TRANSFORMADA: la misma foto re-escalada / recomprimida / espejada.
      Se detecta con SIFT + RANSAC (homografía) y se verifica fotométricamente:
      se proyecta una imagen sobre la otra y se mide la correlación de la
      componente de alta frecuencia (textura fina: pelos, poros, marcas).
      corr_hp >= 0.95, o homografía con determinante < 0 (espejo).  -> se elimina la copia
   c) MISMA LESIÓN, OTRA FOTO (típico de ISIC/HAM10000: varias tomas de la misma
      lesión con otro zoom/color). SIFT verificado con 0.40 <= corr_hp < 0.95,
      más una lista corta de pares confirmados a ojo (splits/manual_same_lesion.csv).
      -> NO se eliminan (son fotos distintas), pero se fuerzan al MISMO split para
         que no haya fuga de información entre train/val/test.
   Se descartaron como criterio pHash y embeddings de ResNet50: en imágenes
   dermatoscópicas (una mancha sobre piel con viñeteado) dan muchos falsos positivos
   entre lesiones distintas, incluso de clases distintas.
3. Si un grupo de copias tiene etiquetas distintas se descarta entero (no pasó).
4. Split estratificado por clase y agrupado por lesión (StratifiedGroupKFold):
   ~70/15/15 train/val/test, semilla 42.

Salidas
-------
- results/dedup/pairs.csv          pares detectados con tipo y métricas
- results/dedup/split_counts.csv   imágenes por clase y split
- results/dedup/examples.png       ejemplos de cada tipo de par
- splits/split_dedup.csv           path, label, split, grupo de lesión, split original
- data/Split_dedup/{train,val,test}/<clase>/   copia física (ignorada por git)

Uso: python scripts/dedup_split.py
"""
import hashlib
import itertools
import os
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "Split_smol"
DST = ROOT / "data" / "Split_dedup"
OUT = ROOT / "results" / "dedup"
SPLITS = ROOT / "splits"
SEED = 42
MAX_SIDE = 400        # lado mayor al que se reescala para SIFT
N_FEAT = 600          # keypoints SIFT por imagen
MIN_INLIERS = 12      # inliers RANSAC mínimos para considerar el par
COPY_THR = 0.95       # corr. alta frecuencia -> misma foto
LESION_THR = 0.40     # corr. alta frecuencia -> misma lesión (otra toma)
MIN_COVERAGE = 0.15   # fracción de la imagen A cubierta por B proyectada

_FEATS = {}


# ----------------------------------------------------------------------------- SIFT
def _gray(p):
    img = cv2.imread(str(SRC / p), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = MAX_SIDE / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _extract(p):
    img = _gray(p)
    kp, des = cv2.SIFT_create(nfeatures=N_FEAT).detectAndCompute(img, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return p, img, pts, des


def _init(feats):
    for p, img, pts, des in feats:
        _FEATS[p] = (img, pts, des)


def _match(pair):
    """Devuelve métricas de matching geométrico + fotométrico para un par."""
    a, b = pair
    ia, ka, da = _FEATS[a]
    ib, kb, db = _FEATS[b]
    res = dict(path_a=a, path_b=b, inliers=0, det=np.nan, coverage=np.nan, corr_hp=np.nan)
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return res
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return res
    src = kb[[m.trainIdx for m in good]]
    dst = ka[[m.queryIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)        # B -> A
    if H is None or mask.sum() < MIN_INLIERS:
        return res
    res["inliers"] = int(mask.sum())
    res["det"] = float(np.linalg.det(H[:2, :2] / H[2, 2]))
    size = (ia.shape[1], ia.shape[0])
    wb = cv2.warpPerspective(ib, H, size, flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full_like(ib, 255), H, size, flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    res["coverage"] = float(valid.mean())
    if valid.sum() < 500:
        return res
    hp = lambda x: x.astype(np.float32) - cv2.GaussianBlur(x.astype(np.float32), (0, 0), 3)
    u, v = hp(ia)[valid], hp(wb)[valid]
    res["corr_hp"] = float(((u - u.mean()) * (v - v.mean())).mean() / (u.std() * v.std() + 1e-6))
    return res


# ----------------------------------------------------------------------------- utils
class UnionFind:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def list_images():
    rows = []
    for split in ("train", "val"):
        for cls in sorted(os.listdir(SRC / split)):
            for f in sorted(os.listdir(SRC / split / cls)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    p = f"{split}/{cls}/{f}"
                    w, h = Image.open(SRC / p).size
                    rows.append(dict(path=p, orig_split=split, label=cls, width=w, height=h,
                                     md5=hashlib.md5((SRC / p).read_bytes()).hexdigest()))
    return pd.DataFrame(rows)


def plot_examples(pairs, path):
    show = pd.concat([pairs[pairs.tipo == t].head(4) for t in ("copia exacta", "copia transformada", "misma lesión")])
    fig, axes = plt.subplots(len(show), 2, figsize=(6, 2.3 * len(show)))
    for r, (_, row) in enumerate(show.iterrows()):
        for c, key in enumerate(("path_a", "path_b")):
            axes[r, c].imshow(Image.open(SRC / row[key]).convert("RGB").resize((200, 150)))
            axes[r, c].set_title(row[key].replace("Tinea Ringworm Candidiasis", "Tinea")[:45], fontsize=6)
            axes[r, c].axis("off")
        axes[r, 0].text(-0.08, 0.5, f"{row.tipo}\ncorr_hp={row.corr_hp:.2f}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = list_images()
    print(f"Imágenes originales: {len(df)} (train={sum(df.orig_split == 'train')}, val={sum(df.orig_split == 'val')})")

    # a) copias exactas
    exact = []
    for _, g in df.groupby("md5"):
        for a, b in itertools.combinations(g.path, 2):
            exact.append(dict(path_a=a, path_b=b, tipo="copia exacta", inliers=np.nan, det=np.nan,
                              coverage=1.0, corr_hp=1.0))
    exact = pd.DataFrame(exact)

    # b) y c) SIFT todos contra todos
    cv2.setNumThreads(1)
    paths = df.path.tolist()
    with Pool(4) as pool:
        feats = pool.map(_extract, paths)
    md5_of = dict(zip(df.path, df.md5))
    cand = [(a, b) for a, b in itertools.combinations(paths, 2) if md5_of[a] != md5_of[b]]
    with Pool(4, initializer=_init, initargs=(feats,)) as pool:
        sift = pd.DataFrame([r for r in pool.map(_match, cand, chunksize=2000) if r["inliers"] >= MIN_INLIERS])
    sift = sift[sift.coverage >= MIN_COVERAGE]
    is_copy = (sift.corr_hp >= COPY_THR) | ((sift.det < 0) & (sift.corr_hp >= LESION_THR))
    sift.loc[is_copy, "tipo"] = "copia transformada"
    sift.loc[~is_copy & (sift.corr_hp >= LESION_THR), "tipo"] = "misma lesión"
    sift = sift.dropna(subset=["tipo"])

    manual = pd.read_csv(SPLITS / "manual_same_lesion.csv")
    manual["tipo"] = "misma lesión"
    manual["corr_hp"] = np.nan
    pairs = pd.concat([exact, sift, manual[["path_a", "path_b", "tipo", "corr_hp"]]], ignore_index=True)
    lab = dict(zip(df.path, df.label))
    spl = dict(zip(df.path, df.orig_split))
    pairs["label_a"] = pairs.path_a.map(lab)
    pairs["label_b"] = pairs.path_b.map(lab)
    pairs["splits"] = pairs.path_a.map(spl) + "-" + pairs.path_b.map(spl)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    print("\nPares detectados (tipo x splits originales):")
    print(pd.crosstab(pairs.tipo, pairs.splits).to_string())
    print("Pares con etiquetas distintas:", int((pairs.label_a != pairs.label_b).sum()))
    plot_examples(pairs, OUT / "examples.png")

    # eliminar copias (exactas + transformadas): se queda la de mayor resolución
    uf = UnionFind(paths)
    for a, b in pairs.loc[pairs.tipo != "misma lesión", ["path_a", "path_b"]].values:
        uf.union(a, b)
    df["copy_group"] = df.path.map(uf.find)
    df["area"] = df.width * df.height
    conflict = {g for g, x in df.groupby("copy_group") if x.label.nunique() > 1}
    keep = (df[~df.copy_group.isin(conflict)]
            .sort_values(["area", "path"], ascending=[False, True])
            .drop_duplicates("copy_group"))
    removed = df[~df.path.isin(keep.path)]
    print(f"\nEliminadas por ser copias: {len(removed)}  (de val: {sum(removed.orig_split == 'val')}, "
          f"de train: {sum(removed.orig_split == 'train')}); grupos en conflicto: {len(conflict)}")
    print(removed.groupby(["label", "orig_split"]).size().to_string())
    clean = keep.sort_values("path").reset_index(drop=True)

    # agrupar "misma lesión" (y copias, ya colapsadas) para el split
    uf2 = UnionFind(clean.path.tolist())
    rep = dict(zip(df.path, df.copy_group))
    rep_kept = dict(zip(clean.copy_group, clean.path))
    for a, b in pairs.loc[pairs.tipo == "misma lesión", ["path_a", "path_b"]].values:
        ka, kb = rep_kept.get(rep[a]), rep_kept.get(rep[b])
        if ka and kb and ka != kb:
            uf2.union(ka, kb)
    clean["lesion_group"] = clean.path.map(uf2.find)
    clean["lesion_group"] = clean.lesion_group.astype("category").cat.codes
    gsz = clean.groupby("lesion_group").size()
    print(f"\nDataset limpio: {len(clean)} imágenes en {len(gsz)} grupos de lesión "
          f"({int((gsz > 1).sum())} grupos con >1 imagen, el mayor con {gsz.max()})")

    # split estratificado por clase y agrupado por lesión: ~70/15/15
    y, g = clean.label.values, clean.lesion_group.values
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    trval_idx, test_idx = next(sgkf.split(clean, y, g))
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(sgkf2.split(trval_idx, y[trval_idx], g[trval_idx]))
    clean["split"] = "train"
    clean.loc[trval_idx[va_rel], "split"] = "val"
    clean.loc[test_idx, "split"] = "test"
    assert clean.groupby("lesion_group").split.nunique().max() == 1

    out = clean[["path", "label", "split", "lesion_group", "orig_split", "width", "height", "md5"]].copy()
    out["path"] = "data/Split_smol/" + out.path
    out.to_csv(SPLITS / "split_dedup.csv", index=False)
    table = pd.crosstab(out.label, out.split)[["train", "val", "test"]]
    table["total"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum()
    table.to_csv(OUT / "split_counts.csv")
    print("\nNuevo split:\n" + table.to_string())

    if DST.exists():
        shutil.rmtree(DST)
    for _, r in out.iterrows():
        d = DST / r.split / r.label
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / r.path, d / Path(r.path).name)
    print(f"\nCopia física en {DST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
