import numpy as np, pandas as pd
from src.ml import sensores as S


def _serie(dias=20, caida=0.0):
    idx = pd.date_range("2019-03-01", periods=24 * dias, freq="1h")
    rng = np.random.default_rng(0)
    base = 40 + 2 * np.sin(2 * np.pi * idx.hour / 24)
    x = pd.DataFrame({f"n{i}": base + rng.normal(0, 0.05, len(idx)) for i in range(5)}, index=idx)
    x.iloc[-24:] -= caida
    return x


def test_contrato_con_poca_historia():
    r = S.evaluar_anomalia(_serie(dias=3))
    assert set(r) >= {"anomalia", "puntuacion", "incertidumbre", "sensores_afectados"}
    assert r["anomalia"] is False and r["incertidumbre"] == 1.0


def test_detecta_caida_de_presion():
    assert S.evaluar_anomalia(_serie(caida=3.0))["anomalia"] is True
    assert S.evaluar_anomalia(_serie(caida=0.0))["anomalia"] is False


def test_validacion_formulario():
    assert S.validar_lectura("", "m", "presion")[2] == "falta"
    assert S.validar_lectura("abc", "m", "presion")[2] == "error"
    assert S.validar_lectura("500", "m", "presion")[2] == "error"
    assert S.validar_lectura("4", "bar", "presion")[0] > 39          # 4 bar ~ 40.8 m
    assert S.validar_lectura("35,5", "m", "presion")[2] == "ok"
