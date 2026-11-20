"""Bloque A - Sensores y ML (AquaWatch AI). Datos: BattLeDIM (L-Town, red simulada)."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]            # carpeta aquawatch (raiz del repo)
VENTANA_H = 72                                        # un evento se detecta si hay alarma <=72 h tras el inicio de la fuga
RESULTADOS = Path(__file__).resolve().parent / "resultados"
PRESIONES_EJEMPLO = ["n1", "n4", "n31", "n54", "n105"]
CAUDALES = ["p227", "p235", "PUMP_1"]
RANGO_PRESION_M = (0.0, 120.0)                        # rango fisico aceptado (m de columna de agua)
RANGO_CAUDAL_M3H = (0.0, 400.0)
UNIDADES_PRESION = {"m": 1.0, "kPa": 1 / 9.80665, "bar": 10.19716, "psi": 0.703070}
UNIDADES_CAUDAL = {"m³/h": 1.0, "L/s": 3.6, "L/min": 0.06}


def ubicar_datos():
    """Busca la carpeta con los CSV de BattLeDIM: variable AQUAWATCH_DATA, data/sensores o ../DATA SET - 1."""
    candidatos = [os.environ.get("AQUAWATCH_DATA", ""), RAIZ / "data" / "sensores", RAIZ.parent / "DATA SET - 1", RAIZ / "DATA SET - 1"]
    for c in candidatos:
        if c and (Path(c) / "2018_SCADA_Pressures.csv").exists():
            return Path(c)
    raise FileNotFoundError("No encuentro los CSV de BattLeDIM. Pon la carpeta en data/sensores o define AQUAWATCH_DATA.")


def _leer(nombre):
    return pd.read_csv(ubicar_datos() / nombre, sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")


def cargar_anio(anio):
    """Presiones, caudales y fugas del anio, a resolucion de 1 hora."""
    p = _leer(f"{anio}_SCADA_Pressures.csv").resample("1h").mean()
    f = _leer(f"{anio}_SCADA_Flows.csv").resample("1h").mean()
    fugas = _leer(f"{anio}_Leakages.csv").resample("1h").max()
    return p, f, fugas


def tabla_eventos(fugas):
    """Un evento por fuga que empieza dentro del anio (las activas el 1 de enero se excluyen)."""
    filas = []
    for tub in fugas:
        act = fugas[tub] > 0
        if act.any() and not act.iloc[0]:
            filas.append((tub, act.idxmax(), act[::-1].idxmax(), fugas[tub].max()))
    return pd.DataFrame(filas, columns=["tuberia", "inicio", "fin", "caudal_max_m3h"]).sort_values("inicio").reset_index(drop=True)


def tabla_modelo(anio, sensores_presion=PRESIONES_EJEMPLO, caudal="PUMP_1"):
    """Tabla pedida por la guia: hora, presion, caudal y marca de fuga."""
    p, f, fugas = cargar_anio(anio)
    return pd.DataFrame({
        "presion_m": p[sensores_presion].mean(axis=1),
        "caudal_m3h": f[caudal],
        "fuga_activa": (fugas.max(axis=1) > 0).astype(int),
        "fuga_total_m3h": fugas.sum(axis=1),
    })


# ----------------------------------------------------------------------------- puntuaciones
def residuo_por_franja(x, dias_ref=14, gap_dias=2):
    """Baseline por franja horaria: valor menos la mediana de la MISMA hora del dia en los `dias_ref` dias previos
    (dejando `gap_dias` de separacion para que una fuga reciente no contamine su propia referencia)."""
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    idx = pd.MultiIndex.from_arrays([x.index.normalize(), x.index.hour])
    for c in x.columns:
        s = x[c]
        piv = s.groupby([s.index.normalize(), s.index.hour]).first().unstack()
        ref = piv.rolling(dias_ref, min_periods=7).median().shift(gap_dias).stack()
        out[c] = s.values - ref.reindex(idx).values
    return out


MIN_HISTORIAL_DIAS = 16                               # minimo para evaluar_anomalia (referencia + escala robusta)


def puntuaciones(x, dias_ref=14, gap_dias=2, min_escala_h=24 * 14):
    """z robusto por sensor. Fuga: baja la presion (signo -) y sube el caudal (signo +)."""
    r = residuo_por_franja(x, dias_ref, gap_dias)
    dia = r.rolling(24, min_periods=20).mean()
    es_q = [c in CAUDALES for c in x.columns]
    piso = np.where(es_q, 0.05, 0.005)
    esc = dia.abs().rolling(24 * 60, min_periods=min_escala_h).median().shift(24) * 1.4826 + piso
    signo = np.where(es_q, 1.0, -1.0)
    return (dia / esc) * signo


def caracteristicas(z):
    """Resumen por hora: presiones y caudales por separado."""
    zp = z[[c for c in z.columns if c not in CAUDALES]].values
    zq = z[[c for c in z.columns if c in CAUDALES]].values
    ordp = np.sort(zp, axis=1)
    return pd.DataFrame({
        "z_max": ordp[:, -1], "z_top3": ordp[:, -3:].mean(axis=1), "z_media": np.nanmean(zp, axis=1),
        "z_desv": np.nanstd(zp, axis=1), "n_sobre_3": (zp > 3).sum(axis=1),
        "zq_max": np.nanmax(zq, axis=1), "hora": z.index.hour,
    }, index=z.index)


def etiquetas(indice, eventos, ventana=VENTANA_H):
    y = pd.Series(0, index=indice)
    for _, e in eventos.iterrows():
        y[e.inicio:e.inicio + pd.Timedelta(hours=ventana)] = 1
    return y


def evaluar_eventos(score, eventos, umbral, ventana=VENTANA_H, margen_dias=7):
    """Metricas por evento: detectados, precision, recall, F1, latencia y falsas alarmas (episodios)."""
    alarma = score > umbral
    lat, hit = [], 0
    for _, e in eventos.iterrows():
        w = alarma[e.inicio:e.inicio + pd.Timedelta(hours=ventana)]
        if w.any():
            hit += 1
            lat.append((w.idxmax() - e.inicio).total_seconds() / 3600)
    cerca = pd.Series(False, index=score.index)
    for _, e in eventos.iterrows():
        cerca[e.inicio - pd.Timedelta(hours=24):e.inicio + pd.Timedelta(hours=ventana + 24 * margen_dias)] = True
    fa = alarma & ~cerca
    episodios = int((fa & ~fa.shift(1, fill_value=False)).sum())
    n = len(eventos)
    prec = hit / (hit + episodios) if hit + episodios else 0.0
    rec = hit / n if n else 0.0
    anios = max(len(score) / 8760, 1e-9)
    return {"eventos": n, "detectados": hit, "perdidos": n - hit, "recall": rec, "precision": prec,
            "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "falsas_alarmas": episodios, "falsas_alarmas_por_mes": episodios / (anios * 12),
            "latencia_mediana_h": float(np.median(lat)) if lat else None}


def umbral_para_falsas_alarmas(score, eventos, max_fa, grilla):
    """Umbral mas sensible que no supera max_fa episodios de falsa alarma."""
    for u in sorted(grilla):
        if evaluar_eventos(score, eventos, u)["falsas_alarmas"] <= max_fa:
            return float(u)
    return float(max(grilla))


# ----------------------------------------------------------------------------- validacion del formulario
def validar_lectura(texto, unidad, tipo):
    """Convierte un texto del formulario a (valor_en_unidad_base | None, mensaje, nivel). nivel: ok | falta | error | aviso."""
    t = (texto or "").strip().replace(",", ".")
    if t == "":
        return None, "dato faltante", "falta"
    try:
        v = float(t)
    except ValueError:
        return None, "no es un numero", "error"
    if not np.isfinite(v):
        return None, "valor no finito", "error"
    conv = UNIDADES_PRESION if tipo == "presion" else UNIDADES_CAUDAL
    v = v * conv[unidad]
    lo, hi = RANGO_PRESION_M if tipo == "presion" else RANGO_CAUDAL_M3H
    if not lo <= v <= hi:
        return None, f"fuera de rango fisico ({lo:g}-{hi:g} {'m' if tipo == 'presion' else 'm³/h'})", "error"
    obs = (20, 60) if tipo == "presion" else (0, 250)
    if not obs[0] <= v <= obs[1]:
        return v, "valido pero fuera de lo observado en la red", "aviso"
    return v, "ok", "ok"


# ----------------------------------------------------------------------------- funcion para el agente
def _cargar_mejor():
    f = RESULTADOS / "mejor_modelo.json"
    return json.load(open(f)) if f.exists() else {"nombre": "baseline", "umbral": 3.0}


def evaluar_anomalia(serie):
    """Contrato (Bloque D). `serie`: DataFrame horario con 33 presiones (y, si se tienen, p227/p235/PUMP_1), >= 16 dias (ideal 40).
    Devuelve {anomalia: bool, puntuacion: float, incertidumbre: 0..1, sensores_afectados: list, modelo: str}."""
    mejor = _cargar_mejor(); umbral = float(mejor["umbral"])
    vacio = {"anomalia": False, "puntuacion": 0.0, "incertidumbre": 1.0, "sensores_afectados": [], "modelo": mejor["nombre"]}
    if not isinstance(serie, pd.DataFrame) or len(serie) < 24 * MIN_HISTORIAL_DIAS:
        return vacio
    x = serie.resample("1h").mean() if isinstance(serie.index, pd.DatetimeIndex) else serie
    z_all = puntuaciones(x, dias_ref=14, min_escala_h=24 * 5)
    z = z_all.iloc[-1].dropna()
    zp = z[[c for c in z.index if c not in CAUDALES]]
    if zp.empty:
        return vacio
    if mejor["nombre"] == "baseline":
        punt = float(zp.max())
    else:
        import joblib
        modelo = joblib.load(RESULTADOS / "modelo.joblib")
        f = caracteristicas(z_all.iloc[[-1]])[modelo["cols"]]
        m = modelo["pipeline"]
        punt = float(m.predict_proba(f)[0, 1]) if mejor["nombre"] == "random_forest" else float(-m.score_samples(f)[0])
    incert = float(np.clip(1 - abs(punt - umbral) / max(abs(umbral), 1e-9), 0, 1))
    return {"anomalia": bool(punt > umbral), "puntuacion": punt, "incertidumbre": incert,
            "sensores_afectados": [str(s) for s in zp[zp > 3].sort_values(ascending=False).index[:5]], "modelo": mejor["nombre"]}
