"""Configuración compartida del Bloque B (Visión)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                       # raíz del repo
FOTOS = Path(os.environ.get("AQUAWATCH_FOTOS", ROOT / "data" / "fotos"))   # carpeta ignorada por git
RAW_DIR = FOTOS / "raw"                  # fotos originales: raw/<clase>/*.jpg
PROC_DIR = FOTOS / "processed"           # fotos 224x224 homogéneas
EXT_DIR = FOTOS / "test_externo"         # fotos propias del equipo: test_externo/<clase>/*.jpg
RES = Path(__file__).resolve().parent / "resultados"   # lo que se sube al repo (pesos, métricas, gráficos)
MANIFEST = RES / "manifest.csv"
REPORTS_DIR = RES
WEIGHTS_PATH = RES / "efficientnet_b0.pt"
BASELINE_PATH = RES / "baseline_rf.joblib"
THRESHOLD_PATH = RES / "umbral.json"
MODELS_DIR = RES

CLASSES = ["corrosion", "humedad", "sin_hallazgo", "indeterminada"]
CLASS_LABELS = {
    "corrosion": "Corrosión visible",
    "humedad": "Humedad aparente",
    "sin_hallazgo": "Sin hallazgo visible",
    "indeterminada": "Imagen indeterminada",
}
HALLAZGOS = ["corrosion", "humedad"]
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SEED = 42
