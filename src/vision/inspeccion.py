"""Bloque B - función para el agente (Bloque D).

    from src.vision.inspeccion import analizar_inspeccion_visual
    analizar_inspeccion_visual("foto.jpg")
    # -> {"clase": "corrosion|humedad|sin_hallazgo|indeterminada",
    #     "etiqueta": "Corrosión visible", "confianza": 0..1, "evaluable": bool,
    #     "clase_modelo": <clase con mayor probabilidad>, "probabilidades": {clase: p},
    #     "umbral": float, "motivo": None | "imagen indeterminada" | "confianza baja",
    #     "modelo": "efficientnet-b0", "error": None | "mensaje"}

Nunca lanza excepciones: si falla (archivo inválido, pesos sin cargar) devuelve evaluable=False y `error`.
Si evaluable=False, `clase` es "indeterminada" y el agente debe pedir otra foto o seguir con incertidumbre.
"""
import io
import json
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from .config import CLASS_LABELS, CLASSES, THRESHOLD_PATH, WEIGHTS_PATH
from .model import build_model, predict_proba

_CACHE = {}


def _cargar():
    if "m" not in _CACHE:
        modelo = build_model(pretrained=False)          # no descarga nada: los pesos están en el repo
        modelo.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
        modelo.eval()
        _CACHE["m"] = modelo
        _CACHE["umbral"] = float(json.load(open(THRESHOLD_PATH, encoding="utf-8"))["umbral_confianza"])
    return _CACHE["m"], _CACHE["umbral"]


def _fallo(msg, umbral=None):
    return {"clase": None, "etiqueta": None, "confianza": 0.0, "evaluable": False, "clase_modelo": None,
            "probabilidades": {}, "umbral": umbral, "motivo": "error", "modelo": "efficientnet-b0", "error": msg}


def analizar_inspeccion_visual(ruta_imagen) -> dict:
    """`ruta_imagen`: ruta (str/Path), bytes, archivo abierto (p. ej. el de st.file_uploader) o PIL.Image."""
    try:
        modelo, umbral = _cargar()
    except Exception as e:                                   # pesos o umbral ausentes / corruptos
        return _fallo(f"Modelo no disponible: {e}")
    try:
        if isinstance(ruta_imagen, Image.Image):
            im = ruta_imagen
        elif isinstance(ruta_imagen, (bytes, bytearray)):
            im = Image.open(io.BytesIO(ruta_imagen))
        elif isinstance(ruta_imagen, (str, Path)):
            im = Image.open(ruta_imagen)
        else:
            im = Image.open(ruta_imagen)                     # objeto tipo archivo
        im = im.convert("RGB")
        im.load()
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError, TypeError, AttributeError) as e:
        return _fallo(f"Archivo de imagen no válido: {e}", umbral)
    try:
        p = predict_proba(modelo, [im])[0]
    except Exception as e:
        return _fallo(f"Error al clasificar: {e}", umbral)

    k = int(p.argmax()); conf = float(p[k]); clase_modelo = CLASSES[k]
    if clase_modelo == "indeterminada":
        motivo = "imagen indeterminada"
    elif conf < umbral:
        motivo = "confianza baja"
    else:
        motivo = None
    evaluable = motivo is None
    clase = clase_modelo if evaluable else "indeterminada"
    return {"clase": clase, "etiqueta": CLASS_LABELS[clase], "confianza": round(conf, 4), "evaluable": evaluable,
            "clase_modelo": clase_modelo, "probabilidades": {c: round(float(x), 4) for c, x in zip(CLASSES, p)},
            "umbral": umbral, "motivo": motivo, "modelo": "efficientnet-b0", "error": None}
