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
    """Carga una ventana de 20 días antes del inicio de la fuga p523 (2019).

    La primera fuga registrada en 2019 es p523 el 2019-01-15 23:00.
    Tomamos [2019-01-15 00:00 - 20 días, 2019-01-15 22:00] para tener
    al menos 16 días de historia y la última hora justo antes de la fuga.

    Devuelve un dict con 'serie', 'descripcion', 'solicitud' y 'info'.
    Si los datos no están disponibles, devuelve 'serie': None y un
    mensaje explicativo en 'error'.
    """
    import pandas as pd

    try:
        from src.ml.sensores import cargar_anio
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

    # Inicio de la primera fuga listada (p523, 2019-01-15 23:00)
    inicio_fuga = pd.Timestamp("2019-01-15 23:00")
    fin_ventana = inicio_fuga - pd.Timedelta(hours=1)      # última hora antes de la fuga
    ini_ventana = fin_ventana - pd.Timedelta(days=20)       # 20 días de historia

    serie = p.loc[ini_ventana:fin_ventana].copy()

    return {
        "serie": serie,
        "descripcion": (
            "Serie de presiones 2019 — 20 días antes del inicio de la fuga p523 "
            f"({inicio_fuga.strftime('%Y-%m-%d %H:%M')}). "
            f"Ventana: {ini_ventana.strftime('%Y-%m-%d')} → {fin_ventana.strftime('%Y-%m-%d %H:%M')}, "
            f"{len(serie)} horas, {serie.shape[1]} sensores."
        ),
        "solicitud": "Fuga sospechosa en sector norte — verificar presión en zona p523",
        "info": f"Fuga real p523: inicio {inicio_fuga}, caudal máx 28.4 m³/h (datos BattLeDIM).",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Escenario B · Foto de inspección
# ---------------------------------------------------------------------------

def escenario_b_foto() -> dict[str, Any]:
    """Busca una foto real en data/fotos/raw/ (ignorada por git).

    Prioridad: corrosion/ > humedad/ > cualquier clase.
    Si no existe ninguna foto, devuelve ruta=None con una instrucción.
    """
    from src.vision.config import RAW_DIR

    candidatos = [
        RAW_DIR / "corrosion",
        RAW_DIR / "humedad",
        RAW_DIR / "sin_hallazgo",
        RAW_DIR / "indeterminada",
    ]
    for carpeta in candidatos:
        if carpeta.is_dir():
            fotos = sorted(carpeta.glob("*.jpg")) + sorted(carpeta.glob("*.jpeg")) + sorted(carpeta.glob("*.png"))
            if fotos:
                ruta = fotos[0]
                clase = carpeta.name
                return {
                    "ruta": str(ruta),
                    "descripcion": f"Foto de {clase}: {ruta.name}",
                    "solicitud": f"Revisión visual de tubería — se detectó indicio de {clase}",
                    "info": f"Clase esperada: {clase}. Ruta: {ruta}",
                    "error": None,
                }

    return {
        "ruta": None,
        "descripcion": "Foto de inspección (no disponible localmente)",
        "solicitud": "Revisión visual de tubería",
        "info": (
            "No se encontraron fotos en data/fotos/raw/. "
            "Coloca imágenes en data/fotos/raw/corrosion/, "
            "data/fotos/raw/humedad/ o sube una foto manualmente."
        ),
        "error": "No hay fotos en data/fotos/raw/.",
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
