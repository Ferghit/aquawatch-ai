"""Entrena EfficientNet-B0: 1) solo la cabeza, 2) todo el modelo con lr bajo.
Guarda los pesos con mejor macro-F1 de VALIDACIÓN (el test no se toca aquí).

Uso: python -m src.vision.train_cnn [--epochs_head 3 --epochs_ft 8]
"""
import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score

from .degradar import degradar
from .config import CLASSES, MANIFEST, MODELS_DIR, PROC_DIR, REPORTS_DIR, SEED, WEIGHTS_PATH
from .metrics import guardar_json
from .model import build_model, predict_proba, to_tensor

AUG = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
    T.RandomHorizontalFlip(), T.RandomRotation(15),
    T.ColorJitter(0.25, 0.25, 0.2, 0.02),
])


def cargar(df, split):
    d = df[df.split == split]
    return [Image.open(PROC_DIR / r).convert("RGB") for r in d.ruta], \
           np.array([CLASSES.index(c) for c in d.clase])


def macro_f1(model, imgs, y):
    p = predict_proba(model, imgs).argmax(1)
    return f1_score(y, p, labels=range(4), average="macro", zero_division=0)


P_DEGRADAR = 0.15   # prob. de convertir una foto limpia de train en 'indeterminada' degradada
IDX_IND = CLASSES.index("indeterminada")
rng_d = random.Random(SEED)


def run_stage(model, params, epochs, lr, tr, va, loss_fn, hist, stage, best, bs=16):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    imgs, y = tr
    for ep in range(epochs):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(imgs)); tot = 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xs, ys = [], []
            for j in idx:
                if y[j] != IDX_IND and rng_d.random() < P_DEGRADAR:
                    xs.append(to_tensor(degradar(AUG(imgs[j]), rng_d))); ys.append(IDX_IND)
                else:
                    xs.append(to_tensor(AUG(imgs[j]))); ys.append(y[j])
            x = torch.stack(xs)
            yy = torch.tensor(ys).long()
            opt.zero_grad(); loss = loss_fn(model(x), yy); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        f1 = macro_f1(model, *va)
        hist.append(dict(etapa=stage, epoca=len(hist) + 1, loss_train=tot / len(imgs), f1_val=f1))
        print(f"[{stage}] ep{len(hist)} loss={tot/len(imgs):.3f} f1_val={f1:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if f1 >= best[0]:
            best[0] = f1
            MODELS_DIR.mkdir(exist_ok=True); torch.save(model.state_dict(), WEIGHTS_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs_head", type=int, default=3)
    ap.add_argument("--epochs_ft", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(1)

    df = pd.read_csv(MANIFEST)
    tr, va = cargar(df, "train"), cargar(df, "val")
    cnt = np.bincount(tr[1], minlength=4)
    w = torch.tensor(cnt.sum() / (4 * cnt), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

    model = build_model()
    hist, best = [], [-1.0]
    for p in model.parameters():
        p.requires_grad = False
    for p in model._fc.parameters():
        p.requires_grad = True
    run_stage(model, model._fc.parameters(), a.epochs_head, 1e-3, tr, va, loss_fn, hist, "cabeza", best)
    for p in model.parameters():
        p.requires_grad = True
    run_stage(model, model.parameters(), a.epochs_ft, 2e-4, tr, va, loss_fn, hist, "fine-tuning", best)
    guardar_json(dict(historial=hist, mejor_f1_val=best[0]), REPORTS_DIR / "historial_entrenamiento.json")
    print("mejor macro-F1 val:", round(best[0], 3))


if __name__ == "__main__":
    main()
