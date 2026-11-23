"""Referencia simple: características hechas a mano + RandomForest (sin deep learning)."""
import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import BASELINE_PATH, CLASSES, IMG_SIZE, MANIFEST, PROC_DIR, REPORTS_DIR, SEED
from .metrics import guardar_json, matriz_confusion, resumen


def features(im: Image.Image) -> np.ndarray:
    """Color (HSV), brillo, nitidez, bordes y textura básica."""
    im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    rgb = np.asarray(im)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = []
    for ch, bins, rng in ((0, 12, 180), (1, 6, 256), (2, 6, 256)):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, rng]).ravel()
        f += list(h / h.sum())
    f += list(rgb.reshape(-1, 3).mean(0) / 255) + list(rgb.reshape(-1, 3).std(0) / 255)
    f += [gray.mean() / 255, gray.std() / 255]
    f += [np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())]                # nitidez
    e = cv2.Canny(gray, 100, 200)
    f += [e.mean() / 255]                                                  # densidad de bordes
    small = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_NEAREST)  # detecta pixelado
    f += [np.log1p(cv2.Laplacian(cv2.resize(small, (IMG_SIZE, IMG_SIZE)), cv2.CV_64F).var())]
    f += [(gray < 25).mean(), (gray > 230).mean()]                         # zonas negras / quemadas
    f += [(hsv[..., 1] > 100).mean() * ((hsv[..., 0] < 25).mean())]       # "óxido": naranja saturado
    return np.array(f, dtype=np.float32)


def cargar(split, df):
    d = df[df.split == split]
    X = np.stack([features(Image.open(PROC_DIR / r)) for r in d.ruta])
    return X, d.clase.tolist()


def main():
    df = pd.read_csv(MANIFEST)
    Xtr, ytr = cargar("train", df)
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("rf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                                   random_state=SEED, n_jobs=1))])
    pipe.fit(Xtr, ytr)
    res = {}
    for split in ("val", "test"):
        X, y = cargar(split, df)
        pred = pipe.predict(X)
        res[split] = resumen(y, pred)
        res[split]["matriz_confusion"] = matriz_confusion(
            y, pred, f"Baseline RF - {split}", REPORTS_DIR / f"cm_baseline_{split}.png")
        print(split, {k: round(v, 3) for k, v in res[split].items() if isinstance(v, float)})
    joblib.dump(pipe, BASELINE_PATH)
    guardar_json(res, REPORTS_DIR / "metricas_baseline.json")


if __name__ == "__main__":
    main()
