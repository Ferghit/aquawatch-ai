"""Bloque B/D - explicación visual con Grad-CAM.

Muestra QUÉ zona de la foto influyó más en la decisión de la red (EfficientNet-B0).
Importante: el modelo clasifica la foto completa; no fue entrenado para localizar.
Por eso el mapa es una zona de influencia aproximada, NO un recuadro exacto del daño.

    from src.vision.explicar import explicar_foto
    r = explicar_foto("foto.jpg")          # ruta, bytes, archivo abierto o PIL.Image
    r["original"], r["superpuesta"]        # PIL.Image
    r["zona"]                              # "parte superior izquierda"
    r["cobertura"]                         # 0..1, fracción de la foto con influencia alta
    r["error"]                             # None | mensaje (nunca lanza excepciones)
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASSES
from .inspeccion import _cargar
from .model import to_tensor

UMBRAL_INFLUENCIA = 0.5          # un píxel se considera "de alta influencia" si el mapa normalizado supera esto


def _abrir(entrada) -> Image.Image:
    if isinstance(entrada, Image.Image):
        im = entrada
    elif isinstance(entrada, (bytes, bytearray)):
        im = Image.open(io.BytesIO(entrada))
    elif isinstance(entrada, (str, Path)):
        im = Image.open(entrada)
    else:
        im = Image.open(entrada)
    im = im.convert("RGB")
    im.load()
    return im


def mapa_grad_cam(modelo, im: Image.Image, clase_idx: int | None = None):
    """Devuelve (cam 0..1 con el tamaño original de la foto, índice de clase explicada, probabilidades)."""
    modelo.eval()
    x = to_tensor(im).unsqueeze(0)
    with torch.enable_grad():
        mapas = modelo.extract_features(x)                 # 1 x 1280 x 7 x 7
        mapas.retain_grad()
        v = modelo._avg_pooling(mapas).flatten(1)
        logits = modelo._fc(modelo._dropout(v))
        probs = torch.softmax(logits, 1)[0].detach().numpy()
        k = int(probs.argmax()) if clase_idx is None else int(clase_idx)
        modelo.zero_grad()
        logits[0, k].backward()
    pesos = mapas.grad.mean(dim=(2, 3), keepdim=True)       # importancia de cada canal
    cam = torch.relu((pesos * mapas).sum(1))[0].detach().numpy()
    cam = cam - cam.min()
    if cam.max() > 1e-9:
        cam = cam / cam.max()
    w, h = im.size                                          # to_tensor estira la foto a 224x224: se deshace aquí
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(cam_img, dtype=np.float32) / 255.0, k, probs


def _colormap(v: np.ndarray) -> np.ndarray:
    """Azul -> verde -> amarillo -> rojo (tipo 'jet'), v en 0..1 -> RGB uint8."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def superponer(im: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Pinta el mapa sobre la foto; las zonas de baja influencia quedan casi transparentes."""
    base = np.asarray(im.convert("RGB"), dtype=np.float32)
    color = _colormap(cam).astype(np.float32)
    a = (alpha * np.clip(cam * 1.6, 0, 1))[..., None]       # menos opacidad donde casi no influye
    return Image.fromarray(np.clip(base * (1 - a) + color * a, 0, 255).astype(np.uint8))


def describir_zona(cam: np.ndarray, umbral: float = UMBRAL_INFLUENCIA):
    """Texto simple de dónde se concentra la influencia (centro de masa) y qué fracción de la foto cubre."""
    alta = cam >= umbral
    cobertura = float(alta.mean())
    if not alta.any():
        return "sin zona dominante", cobertura
    h, w = cam.shape
    ys, xs = np.nonzero(alta)
    peso = cam[alta]
    cy = float((ys * peso).sum() / peso.sum()) / h
    cx = float((xs * peso).sum() / peso.sum()) / w
    vert = "superior" if cy < 0.38 else ("inferior" if cy > 0.62 else "central")
    hor = "izquierda" if cx < 0.38 else ("derecha" if cx > 0.62 else "central")
    if vert == "central" and hor == "central":
        zona = "centro de la foto"
    elif vert == "central":
        zona = f"zona {hor} de la foto"
    elif hor == "central":
        zona = f"parte {vert} de la foto"
    else:
        zona = f"parte {vert} {hor}"
    if cobertura >= 0.55:
        zona = "toda la foto (influencia dispersa)"
    return zona, cobertura


def explicar_foto(entrada, clase: str | None = None) -> dict:
    """Grad-CAM de la clase indicada (o de la que el modelo considera más probable). Nunca lanza excepciones."""
    vacio = {"original": None, "superpuesta": None, "mapa": None, "clase_explicada": None,
             "zona": None, "cobertura": None, "error": None}
    try:
        modelo, _ = _cargar()
    except Exception as e:
        return {**vacio, "error": f"Modelo no disponible: {e}"}
    try:
        im = _abrir(entrada)
    except Exception as e:
        return {**vacio, "error": f"Archivo de imagen no válido: {e}"}
    try:
        idx = CLASSES.index(clase) if clase in CLASSES else None
        cam, k, _ = mapa_grad_cam(modelo, im, idx)
        zona, cobertura = describir_zona(cam)
        return {"original": im, "superpuesta": superponer(im, cam), "mapa": cam,
                "clase_explicada": CLASSES[k], "zona": zona, "cobertura": cobertura, "error": None}
    except Exception as e:
        return {**vacio, "original": im, "error": f"No se pudo generar el mapa: {e}"}
