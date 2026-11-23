import io
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from src.vision import config as C
from src.vision.inspeccion import analizar_inspeccion_visual

CLAVES = {"clase", "etiqueta", "confianza", "evaluable", "clase_modelo", "probabilidades", "umbral", "motivo", "modelo", "error"}


def _jpg(im):
    b = io.BytesIO(); im.save(b, "JPEG"); return b.getvalue()


def test_formato_de_salida():
    r = analizar_inspeccion_visual(Image.new("RGB", (300, 200), (150, 80, 40)))
    assert CLAVES <= set(r) and r["error"] is None
    assert r["clase"] in C.CLASSES and 0 <= r["confianza"] <= 1
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-3


def test_acepta_bytes_y_es_determinista():
    im = Image.new("RGB", (256, 256), (120, 120, 200))
    assert analizar_inspeccion_visual(_jpg(im))["probabilidades"] == analizar_inspeccion_visual(_jpg(im))["probabilidades"]


def test_archivo_inexistente_no_lanza_excepcion():
    r = analizar_inspeccion_visual("no_existe.jpg")
    assert r["evaluable"] is False and r["error"] and r["clase"] is None


def test_archivo_que_no_es_imagen():
    r = analizar_inspeccion_visual(b"esto no es una imagen")
    assert r["evaluable"] is False and "no válido" in r["error"]


def test_imagen_negra_no_es_evaluable():
    r = analizar_inspeccion_visual(Image.new("RGB", (224, 224), (8, 8, 8)))
    assert r["evaluable"] is False and r["clase"] == "indeterminada"


def test_no_evaluable_siempre_devuelve_indeterminada():
    for color in [(0, 0, 0), (255, 255, 255), (128, 128, 128)]:
        r = analizar_inspeccion_visual(Image.new("RGB", (224, 224), color))
        if not r["evaluable"]:
            assert r["clase"] == "indeterminada" and r["motivo"] in ("imagen indeterminada", "confianza baja")


@pytest.mark.skipif(not C.MANIFEST.exists(), reason="sin manifest")
def test_no_hay_fuga_entre_conjuntos():
    df = pd.read_csv(C.MANIFEST)
    assert (df.groupby("grupo").split.nunique() == 1).all()
    assert set(df.split) == {"train", "val", "test"}
