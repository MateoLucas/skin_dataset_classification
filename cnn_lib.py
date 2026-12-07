"""Librería del TP de CNNs: datos, augmentations, modelos, entrenamiento y logging.

Usada por los scripts de scripts/ y por los notebooks 4_* y 5_*.
"""
import hashlib
import random
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
SPLIT_CSV = ROOT / "splits" / "split_dedup.csv"
CACHE_DIR = ROOT / "data" / "cache"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================================ reproducibilidad
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_torch(threads: int = 4):
    torch.set_num_threads(threads)
    cv2.setNumThreads(0)


# ============================================================================ datos
def load_split(csv=SPLIT_CSV):
    df = pd.read_csv(csv)
    classes = sorted(df.label.unique())
    df["y"] = df.label.map({c: i for i, c in enumerate(classes)})
    return df, classes


def load_images(paths, size: int):
    """Carga y redimensiona (a size x size) todas las imágenes una sola vez.

    Se cachea en data/cache/ como .npy (uint8) para no decodificar JPEGs de
    1024x768 en cada época: en CPU eso dominaría el tiempo de entrenamiento.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5("\n".join(paths).encode()).hexdigest()[:10]
    f = CACHE_DIR / f"imgs_{size}_{len(paths)}_{key}.npy"
    if f.exists():
        return np.load(f)
    arr = np.stack([
        np.asarray(Image.open(ROOT / p).convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)
        for p in paths
    ])
    np.save(f, arr)
    return arr


class ArrayDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, np.asarray(labels), transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(image=self.images[i])["image"], int(self.labels[i])


# ============================================================================ augmentations
AUG_LEVELS = ["none", "flips", "geo", "geo_color", "heavy"]


def build_transforms(aug: str, size: int):
    """Pipelines de data augmentation, de menos a más agresivo.

    - none:      solo normalización.
    - flips:     flips H/V + rotaciones de 90° (una lesión no tiene "arriba").
    - geo:       flips + RandomResizedCrop (zoom/recorte) + Affine (rotación libre, traslación).
    - geo_color: geo + jitter de brillo/contraste/saturación/tono (distintas cámaras e iluminación).
    - heavy:     geo_color + blur/ruido + CoarseDropout (tapa parches: obliga a mirar toda la lesión).
    """
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    eval_tf = A.Compose([A.Resize(size, size)] + norm)
    flips = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    geo = [A.RandomResizedCrop(size=(size, size), scale=(0.6, 1.0), ratio=(0.8, 1.25), p=1.0),
           A.Affine(rotate=(-45, 45), translate_percent=(-0.05, 0.05), border_mode=cv2.BORDER_REFLECT_101, p=0.7)]
    color = [A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04, p=0.8)]
    heavy = [A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.GaussNoise(std_range=(0.02, 0.06))], p=0.3),
             A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(0.05, 0.15),
                             hole_width_range=(0.05, 0.15), fill=0, p=0.5)]
    if aug == "none":
        t = [A.Resize(size, size)]
    elif aug == "flips":
        t = [A.Resize(size, size)] + flips
    elif aug == "geo":
        t = geo + flips
    elif aug == "geo_color":
        t = geo + flips + color
    elif aug == "heavy":
        t = geo + flips + color + heavy
    else:
        raise ValueError(aug)
    return A.Compose(t + norm), eval_tf


# ============================================================================ modelos
def _conv(cin, cout, k, s, p, bn):
    layers = [nn.Conv2d(cin, cout, k, s, p, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return layers


class AlexNetSmall(nn.Module):
    """Topología AlexNet (Krizhevsky 2012) adaptada a imágenes chicas y pocos datos.

    Igual que AlexNet: 5 convoluciones (filtros grandes al principio, 3x3 después),
    3 max-pool 3x3/2 solapados, y 2 capas densas ocultas con Dropout antes de la salida.
    Cambios:
      * canales escalados por `width` (AlexNet torchvision: 64-192-384-256-256),
      * capas densas de `fc` unidades en vez de 4096 (con ~600 imágenes 4096 es absurdo),
      * `stem`: "alexnet" = conv1 11x11 stride 4 (original); "fine" = 5x5 stride 2
        (conserva más detalle en imágenes de 96-128 px),
      * BatchNorm opcional después de cada conv/densa y antes de la ReLU
        (AlexNet original usaba Local Response Normalization),
      * AdaptiveAvgPool antes del flatten para aceptar cualquier tamaño de entrada,
      * Dropout2d opcional en las convoluciones (`conv_dropout`).
    """

    def __init__(self, num_classes=9, width=1.0, fc=512, bn=True, dropout=0.5, conv_dropout=0.0,
                 stem="alexnet", pool_out=3, init="kaiming"):
        super().__init__()
        c = [max(8, int(round(x * width))) for x in (64, 192, 384, 256, 256)]
        k1, s1, p1 = (11, 4, 2) if stem == "alexnet" else (5, 2, 2)
        cd = (lambda: [nn.Dropout2d(conv_dropout)]) if conv_dropout > 0 else (lambda: [])
        self.features = nn.Sequential(
            *_conv(3, c[0], k1, s1, p1, bn), nn.MaxPool2d(3, 2), *cd(),
            *_conv(c[0], c[1], 5, 1, 2, bn), nn.MaxPool2d(3, 2), *cd(),
            *_conv(c[1], c[2], 3, 1, 1, bn),
            *_conv(c[2], c[3], 3, 1, 1, bn),
            *_conv(c[3], c[4], 3, 1, 1, bn), nn.MaxPool2d(3, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(pool_out)
        flat = c[4] * pool_out * pool_out

        def dense(i, o):
            return [nn.Linear(i, o, bias=not bn)] + ([nn.BatchNorm1d(o)] if bn else []) + [nn.ReLU(inplace=True)]

        self.classifier = nn.Sequential(
            nn.Dropout(dropout), *dense(flat, fc),
            nn.Dropout(dropout), *dense(fc, fc),
            nn.Linear(fc, num_classes),
        )
        self._init_weights(init)

    def _init_weights(self, init):
        """He/Kaiming (default, pensada para ReLU), Xavier/Glorot, uniforme U(-0.05, 0.05) o el
        default de PyTorch. Bias en cero (ver sección 8 de Preguntas.md)."""
        if init == "pytorch":
            return
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if init == "kaiming":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif init == "uniform":
                    nn.init.uniform_(m.weight, -0.05, 0.05)
                else:
                    raise ValueError(init)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.features(x)), 1))


def build_pretrained(arch: str, num_classes: int, dropout: float = 0.3):
    """Modelos de torchvision con pesos de ImageNet y cabeza nueva (transfer learning)."""
    import torchvision.models as tvm
    if arch == "alexnet":
        m = tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        head = m.classifier
    elif arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
        head = m.fc
    elif arch == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
        head = m.fc
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[-1].in_features, num_classes))
        head = m.classifier
    elif arch == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        head = m.classifier
    else:
        raise ValueError(arch)
    return m, head


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================ entrenamiento
def make_optimizer(name, params, lr, weight_decay, momentum=0.9):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay)
    raise ValueError(name)


@torch.no_grad()
def predict(model, loader, bf16=True, tta=False):
    """Devuelve (logits, labels). tta=True promedia las 8 variantes de flips/rotaciones."""
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            if tta:
                lo = 0
                for fl in (False, True):
                    xx = torch.flip(x, dims=[3]) if fl else x
                    for k in range(4):
                        lo = lo + torch.softmax(model(torch.rot90(xx, k, dims=[2, 3])).float(), 1)
                logits = torch.log(lo / 8)
            else:
                logits = model(x).float()
        outs.append(logits.float())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys)


def run_epoch(model, loader, criterion, optimizer=None, bf16=True, scheduler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.set_grad_enabled(train), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = model(x)
            loss = criterion(out.float(), y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        tot_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, 100.0 * correct / n


DEFAULTS = dict(
    model="alexnet_small", width=1.0, fc=512, bn=True, dropout=0.5, conv_dropout=0.0, stem="alexnet",
    img_size=128, aug="geo_color", optimizer="adamw", lr=1e-3, weight_decay=1e-4, batch_size=32,
    epochs=80, patience=20, label_smoothing=0.0, seed=42, bf16=True, init="kaiming", log_hist=False,
    # transfer learning
    pretrained_arch=None, freeze_epochs=0, backbone_lr_mult=0.1,
)


class Logger:
    """Loguea cada corrida en TensorBoard (curvas), MLflow (HP + métricas) y CSV (para el repo)."""

    def __init__(self, experiment, run_name, cfg, use_mlflow=True):
        from torch.utils.tensorboard import SummaryWriter
        self.experiment, self.run_name, self.cfg = experiment, run_name, cfg
        self.dir = ROOT / "results" / experiment
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(log_dir=str(ROOT / "runs" / experiment / run_name))
        self.history = []
        self.use_mlflow = use_mlflow
        if use_mlflow:
            import mlflow
            mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
            mlflow.set_experiment(experiment)
            self.mlflow = mlflow
            self.run = mlflow.start_run(run_name=run_name)
            mlflow.log_params({k: v for k, v in cfg.items()})

    def epoch(self, ep, **m):
        for k, v in m.items():
            self.tb.add_scalar(k.replace("_", "/", 1), v, ep)
        if self.use_mlflow:
            self.mlflow.log_metrics({k.replace("/", "_"): v for k, v in m.items()}, step=ep)
        self.history.append(dict(run=self.run_name, epoch=ep, **m))

    def finish(self, summary):
        hp = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in self.cfg.items()}
        hp = {k: ("None" if v is None else v) for k, v in hp.items()}
        self.tb.add_hparams(hp, {f"hparam/{k}": v for k, v in summary.items() if isinstance(v, (int, float))},
                            run_name=".")
        self.tb.close()
        if self.use_mlflow:
            self.mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
            self.mlflow.end_run()
        row = dict(run=self.run_name, **self.cfg, **summary)
        f = self.dir / "runs.csv"
        new = pd.DataFrame([row])
        if f.exists():  # se re-escribe completo: si cambian las columnas no se desalinean
            new = pd.concat([pd.read_csv(f), new], ignore_index=True)
        new.to_csv(f, index=False)
        h = self.dir / "history.csv"
        pd.DataFrame(self.history).to_csv(h, mode="a", header=not h.exists(), index=False)


def cache_size_for(img_size):
    """Se guarda la imagen un 25% más grande que la entrada: los recortes aleatorios
    (RandomResizedCrop) conservan detalle en vez de ampliar píxeles."""
    return int(round(img_size * 1.25))


def get_data(img_size, cache_size=None):
    """Imágenes en memoria (uint8) + labels para cada split."""
    df, classes = load_split()
    cache_size = cache_size or img_size
    imgs = load_images(df.path.tolist(), cache_size)
    data = {}
    for s in ("train", "val", "test"):
        m = (df.split == s).values
        data[s] = (imgs[m], df.y.values[m])
    return data, classes


def train(cfg: dict, experiment: str, run_name: str, data=None, classes=None, save_model=False,
          use_mlflow=True, verbose=True):
    """Entrena un modelo con la configuración `cfg` y devuelve un resumen.

    - Selección del mejor epoch por accuracy de validación (desempate: menor loss de val).
    - Early stopping si val acc no mejora en `patience` épocas.
    - LR con warmup lineal (3 épocas) + coseno hasta `epochs`.
    - El test se evalúa SOLO en el checkpoint elegido por val (no se usa para elegir nada).
    """
    cfg = {**DEFAULTS, **cfg}
    setup_torch()
    set_seed(cfg["seed"])
    if data is None:
        data, classes = get_data(cfg["img_size"], cache_size_for(cfg["img_size"]))
    train_tf, eval_tf = build_transforms(cfg["aug"], cfg["img_size"])
    g = torch.Generator().manual_seed(cfg["seed"])
    tr = DataLoader(ArrayDataset(*data["train"], train_tf), batch_size=cfg["batch_size"], shuffle=True,
                    drop_last=True, generator=g, num_workers=0)
    va = DataLoader(ArrayDataset(*data["val"], eval_tf), batch_size=128)
    te = DataLoader(ArrayDataset(*data["test"], eval_tf), batch_size=128)

    if cfg["pretrained_arch"]:
        model, head = build_pretrained(cfg["pretrained_arch"], len(classes), cfg["dropout"])
        head_ids = {id(p) for p in head.parameters()}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        groups = [dict(params=backbone, lr=cfg["lr"] * cfg["backbone_lr_mult"]),
                  dict(params=list(head.parameters()), lr=cfg["lr"])]
    else:
        model = AlexNetSmall(len(classes), cfg["width"], cfg["fc"], cfg["bn"], cfg["dropout"],
                             cfg["conv_dropout"], cfg["stem"], init=cfg["init"])
        backbone = []
        groups = [dict(params=list(model.parameters()), lr=cfg["lr"])]
    model = model.to(memory_format=torch.channels_last)
    cfg["n_params"] = count_parameters(model)

    opt = make_optimizer(cfg["optimizer"], groups, cfg["lr"], cfg["weight_decay"])
    steps = len(tr) * cfg["epochs"]
    warm = len(tr) * 3
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    log = Logger(experiment, run_name, cfg, use_mlflow=use_mlflow)
    best = dict(val_acc=-1, val_loss=1e9, epoch=-1)
    best_state = None
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        frozen = ep < cfg["freeze_epochs"]
        for p in backbone:
            p.requires_grad_(not frozen)
        if cfg["log_hist"] and ep in (0, 5, 20, 50):
            for n_, p_ in model.named_parameters():
                log.tb.add_histogram(n_, p_.detach().float(), ep)
        tl, ta = run_epoch(model, tr, crit, opt, cfg["bf16"], sched)
        vl, vacc = run_epoch(model, va, crit, None, cfg["bf16"])
        log.epoch(ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=vacc, lr=opt.param_groups[-1]["lr"])
        if vacc > best["val_acc"] or (vacc == best["val_acc"] and vl < best["val_loss"]):
            best = dict(val_acc=vacc, val_loss=vl, epoch=ep, train_acc=ta, train_loss=tl)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[{run_name}] ep {ep:3d} train {tl:.3f}/{ta:5.1f}  val {vl:.3f}/{vacc:5.1f}  "
                  f"best {best['val_acc']:.1f}@{best['epoch']}  {time.time() - t0:5.0f}s", flush=True)
        if ep - best["epoch"] >= cfg["patience"]:
            break
        if not np.isfinite(tl):
            break

    model.load_state_dict(best_state)
    lo, y = predict(model, te, cfg["bf16"])
    test_acc = 100.0 * (lo.argmax(1) == y).float().mean().item()
    test_loss = nn.functional.cross_entropy(lo, y).item()
    summary = dict(best_epoch=best["epoch"], epochs_run=ep + 1, best_val_acc=best["val_acc"],
                   best_val_loss=best["val_loss"], train_acc_at_best=best["train_acc"],
                   train_loss_at_best=best["train_loss"], test_acc=test_acc, test_loss=test_loss,
                   minutes=(time.time() - t0) / 60)
    log.finish(summary)
    if save_model:
        d = ROOT / "models"
        d.mkdir(exist_ok=True)
        torch.save(dict(cfg=cfg, classes=classes, state_dict=best_state), d / f"{experiment}__{run_name}.pt")
    return summary, model
