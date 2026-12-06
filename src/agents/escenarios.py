"""Bloque D · Tres escenarios precargados para la página del agente.

Escenario A: Serie de presión con anomalía real (2019, fuga p523).
Escenario B: Foto de inspección desde data/fotos/raw/ (si existe), o imagen sintética.
Escenario C: Consulta al manual sobre inspección de tuberías con corrosión.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Escenario A · Serie con anomalía real (fuga p523, inicio 2019-01-15 23:00)
# ---------------------------------------------------------------------------

def escenario_a_serie_anomalia() -> dict[str, Any]:
    """Carga la ventana inicial de 2019 (16 días, 384 h) hasta después del inicio de la fuga p523.

    El CSV de 2019 comienza el 2019-01-01 00:00 y la primera fuga (p523) inicia el
    2019-01-15 23:00. Tomamos [2019-01-01 00:00, 2019-01-16 23:00] (384 filas =
    16 días = MIN_HISTORIAL_DIAS * 24 h), suficiente para que evaluar_anomalia()
    calcule la línea base y detecte la caída de presión.

    Devuelve un dict con 'serie', 'descripcion', 'solicitud', 'info' y 'error'.
    Si los datos no están disponibles o la serie tiene menos de 384 filas,
    devuelve 'serie': None y un mensaje explicativo en 'error'.
    """
    import pandas as pd
    from src.ml.sensores import MIN_HISTORIAL_DIAS, cargar_anio

    try:
        p, _f, _fugas = cargar_anio(2019)
    except FileNotFoundError as exc:
        return {
            "serie": None,
            "descripcion": "Serie con anomalía (fuga p523, 2019)",
            "solicitud": "Fuga sospechosa en sector norte — verificar presión en zona p523",
            "error": str(exc),
            "info": "Los CSV de BattLeDIM no están disponibles. "
                    "Colócalos en data/sensores/ o define AQUAWATCH_DATA.",
        }
    except Exception as exc:
        return {
            "serie": None,
            "descripcion": "Serie con anomalía (fuga p523, 2019)",
            "solicitud": "Fuga sospechosa en sector norte — verificar presión en zona p523",
            "error": str(exc),
            "info": "Error al cargar los datos de sensores.",
        }

    # Ventana desde el inicio de 2019 hasta 24 h después del inicio de p523 (384 filas)
    inicio_fuga = pd.Timestamp("2019-01-15 23:00")
    ini_ventana = pd.Timestamp("2019-01-01 00:00")
    fin_ventana = pd.Timestamp("2019-01-16 23:00")

    serie = p.loc[ini_ventana:fin_ventana].copy()
    min_filas = 24 * MIN_HISTORIAL_DIAS
    if len(serie) < min_filas:
        msg = (
            f"La serie extraída tiene {len(serie)} filas y se requieren al menos "
            f"{min_filas} filas ({MIN_HISTORIAL_DIAS} días horarios) para evaluar anomalías."
        )
        return {
            "serie": None,
            "descripcion": "Serie con anomalía (fuga p523, 2019)",
            "solicitud": "Fuga sospechosa en sector norte — verificar presión en zona p523",
            "error": msg,
            "info": msg,
        }

    return {
        "serie": serie,
        "descripcion": (
            "Serie de presiones 2019 — ventana de 16 días con inicio de fuga p523 "
            f"({inicio_fuga.strftime('%Y-%m-%d %H:%M')}). "
            f"Ventana: {ini_ventana.strftime('%Y-%m-%d %H:%M')} → {fin_ventana.strftime('%Y-%m-%d %H:%M')}, "
            f"{len(serie)} horas, {serie.shape[1]} sensores."
        ),
        "solicitud": "Fuga sospechosa en sector norte — verificar presión en zona p523",
        "info": (
            f"Fuga real p523: inicio {inicio_fuga.strftime('%Y-%m-%d %H:%M')}, "
            "caudal máx 28.4 m³/h (datos BattLeDIM, 384 filas)."
        ),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Escenario B · Foto de inspección
# ---------------------------------------------------------------------------

def escenario_b_foto() -> dict[str, Any]:
    """Foto de ejemplo para la demo.

    Busca primero en data/ejemplos_fotos/ (viene en el repo, así funciona en cualquier PC) y,
    si no hay, en data/fotos/raw/ (ignorada por git). Prioridad: corrosion > humedad > sin_hallazgo > indeterminada.
    """
    from src.vision.config import RAW_DIR

    ejemplos = RAIZ / "data" / "ejemplos_fotos"
    for clase in ("corrosion", "humedad", "sin_hallazgo", "indeterminada"):
        fotos = []
        for carpeta, patron in ((ejemplos, f"{clase}*"), (RAW_DIR / clase, "*")):
            if carpeta.is_dir():
                fotos = sorted(f for ext in ("jpg", "jpeg", "png") for f in carpeta.glob(f"{patron}.{ext}"))
            if fotos:
                break
        if fotos:
            ruta = fotos[0]
            return {
                "ruta": str(ruta),
                "descripcion": f"Foto de ejemplo ({clase}): {ruta.name}",
                "solicitud": f"Revisión visual de tubería — se detectó indicio de {clase}",
                "info": (
                    f"Clase esperada: {clase}. Es una foto de ejemplo del repo; "
                    "también puedes subir la tuya en el formulario."
                ),
                "error": None,
            }

    return {
        "ruta": None,
        "descripcion": "Foto de inspección (no disponible localmente)",
        "solicitud": "Revisión visual de tubería",
        "info": (
            "No se encontraron fotos de ejemplo en data/ejemplos_fotos/ ni en data/fotos/raw/. "
            "Sube una foto manualmente en el formulario."
        ),
        "error": "No hay fotos de ejemplo.",
    }


# ---------------------------------------------------------------------------
# Escenario C · Consulta al manual (corrosión)
# ---------------------------------------------------------------------------

def escenario_c_manual() -> dict[str, Any]:
    """Devuelve la consulta y solicitud para el escenario de manual con corrosión."""
    return {
        "consulta": "inspección de tuberías con corrosión: pasos de revisión y mantenimiento",
        "solicitud": "Tubería con signos de corrosión — necesito protocolo de inspección y fuentes documentales",
        "descripcion": (
            "Consulta al manual de mantenimiento sobre inspección de tuberías con corrosión. "
            "El plan de inspección saldrá de los fragmentos recuperados, con cita y página."
        ),
        "info": (
            "Si el índice del manual no está construido (data/manuales/originales/ ausente), "
            "el agente mostrará el error sin romperse."
        ),
    }
