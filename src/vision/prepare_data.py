"""Paso 3-6 del Bloque B: inventario, agrupación de copias, redimensionado y división.

Uso:  python -m src.vision.prepare_data

- Lee data/vision/raw/<clase>/*.jpg
- Redimensiona TODAS las fotos a 224x224 (en el dataset original cada clase venía con un
  tamaño distinto: 360, 640 y 224 px; el modelo podría aprender el tamaño en vez del contenido).
- Agrupa copias/aumentaciones de la misma foto original (similitud de embeddings con y sin volteo).
- Divide 70/15/15 por GRUPO (nunca separa copias de una misma foto) y estratificado por clase.
- Escribe data/vision/manifest.csv
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch
from efficientnet_pytorch import EfficientNet
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASSES, IMG_SIZE, MANIFEST, MEAN, PROC_DIR, RAW_DIR, SEED, STD

SIM_THRESHOLD = 0.70   # similitud coseno a partir de la cual dos fotos se consideran "la misma"


def _load(path):
    im = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return im


def _embeddings(imgs):
    torch.set_num_threads(1)
    net = EfficientNet.from_pretrained("efficientnet-b0").eval()
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            x = torch.stack([torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255
                             for im in imgs[i:i + 16]])
            x = (x - mean) / std
            a = net.extract_features(x).mean((2, 3))
            b = net.extract_features(torch.flip(x, [3])).mean((2, 3))   # versión volteada
            out.append(torch.stack([a, b], 1).numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=-1, keepdims=True)


def main():
    rows = []
    for c in CLASSES:
        for p in sorted((RAW_DIR / c).glob("*.jpg")):
            with Image.open(p) as im:
                w, h = im.size
            rows.append(dict(clase=c, archivo_original=p.name, ancho_original=w, alto_original=h))
    df = pd.DataFrame(rows)
    df["origen"] = np.where(df.clase == "indeterminada", "degradada",
                            "roboflow (completar en DATASETS.md)")

    imgs = []
    for r in df.itertuples():
        im = _load(RAW_DIR / r.clase / r.archivo_original)
        dest = PROC_DIR / r.clase
        dest.mkdir(parents=True, exist_ok=True)
        im.save(dest / r.archivo_original, quality=95)
        imgs.append(im)
    df["ruta"] = [f"{r.clase}/{r.archivo_original}" for r in df.itertuples()]

    emb = _embeddings(imgs)
    a, b = emb[:, 0], emb[:, 1]
    sim = np.maximum(a @ a.T, a @ b.T)
    np.fill_diagonal(sim, 0)
    n_grp, grupo = csgraph.connected_components(sp.csr_matrix(sim > SIM_THRESHOLD))
    df["grupo"] = grupo
    print(f"{len(df)} fotos -> {n_grp} grupos de copias (umbral {SIM_THRESHOLD})")

    df["split"] = "train"
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [te for _, te in sgkf.split(df, df.clase, df.grupo)]
    df.loc[folds[0], "split"] = "test"
    df.loc[folds[1], "split"] = "val"

    # comprobación: ningún grupo en más de un split
    assert (df.groupby("grupo").split.nunique() == 1).all()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    print(pd.crosstab(df.clase, df.split, margins=True))


if __name__ == "__main__":
    main()
