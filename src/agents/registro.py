"""Bloque D · Registro de órdenes de inspección en modo simulación.

No escribe en ningún sistema real. Guarda cada orden aprobada como
una línea JSON en outputs/ordenes.json (JSON-Lines).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[2]
ARCHIVO_ORDENES = RAIZ / "outputs" / "ordenes.json"


def registrar_orden_inspeccion(
    *,
    solicitud: str,
    sensores_afectados: list[str],
    hallazgo_visual: str | None,
    pasos: list[str],
    fuentes: list[str],
    puntuacion_anomalia: float,
    confianza_visual: float | None,
    tecnico: str = "Técnico (simulación)",
    aprobado: bool = True,
) -> dict[str, Any]:
    """Registra una orden en modo simulación.

    Returns
    -------
    dict  Registro guardado (incluye id y timestamp).
    """
    orden = {
        "id": datetime.now(tz=timezone.utc).strftime("ORD-%Y%m%d-%H%M%S-%f"),
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "simulacion": True,
        "aprobado": aprobado,
        "tecnico": tecnico,
        "solicitud": solicitud,
        "sensores_afectados": sensores_afectados,
        "hallazgo_visual": hallazgo_visual,
        "pasos_inspeccion": pasos,
        "fuentes": fuentes,
        "puntuacion_anomalia": puntuacion_anomalia,
        "confianza_visual": confianza_visual,
    }
    try:
        ARCHIVO_ORDENES.parent.mkdir(parents=True, exist_ok=True)
        with ARCHIVO_ORDENES.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(orden, ensure_ascii=False) + "\n")
    except OSError as exc:
        orden["_error_escritura"] = str(exc)
    return orden
