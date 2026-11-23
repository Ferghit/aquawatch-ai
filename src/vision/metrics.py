"""Métricas y gráficos compartidos del Bloque B."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from .config import CLASSES, HALLAZGOS


def resumen(y_true, y_pred):
    """y_* son listas de nombres de clase."""
    yt, yp = np.array(y_true), np.array(y_pred)
    hall = np.isin(yt, HALLAZGOS)
    rec_det = float(np.isin(yp[hall], HALLAZGOS).mean()) if hall.any() else float("nan")
    rec_exacto = float((yp[hall] == yt[hall]).mean()) if hall.any() else float("nan")
    rep = classification_report(yt, yp, labels=CLASSES, output_dict=True, zero_division=0)
    return {
        "n": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)),
        "recall_hallazgos_deteccion": rec_det,   # corrosión/humedad reales marcadas como algún hallazgo
        "recall_hallazgos_exacto": rec_exacto,   # ... y con la clase correcta
        "por_clase": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for c in CLASSES},
    }


def matriz_confusion(y_true, y_pred, titulo, ruta):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right"); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(titulo)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(ruta, dpi=130); plt.close(fig)
    return cm.tolist()


def guardar_json(obj, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
