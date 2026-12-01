"""Bloque D · Estado tipado y grafo LangGraph de AquaWatch AI.

Importa las funciones de A, B y C sin modificarlas.
Ningún nodo usa claves externas (GOOGLE_API_KEY, GROQ_API_KEY…).
"""
from __future__ import annotations

from typing import Any, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END

from src.agents.nodos import (
    nodo_ingestar_sensores,
    nodo_detectar_anomalia,
    nodo_pedir_foto,
    nodo_analizar_foto,
    nodo_recuperar_manual,
    nodo_proponer_inspeccion,
    nodo_validar_tecnico,
)

# ---------------------------------------------------------------------------
# Constantes del agente — definidas en UN solo lugar y documentadas aquí.
# ---------------------------------------------------------------------------

# Si la incertidumbre del resultado de anomalía supera este valor, el agente
# se detiene antes de proponer la inspección y explica el motivo al usuario.
# Rango: 0.0 (certeza total) .. 1.0 (máxima incertidumbre).
UMBRAL_INCERTIDUMBRE: float = 0.80

# Número máximo de veces que se solicita una nueva foto cuando la anterior
# no es evaluable. Después de agotarlos, el flujo continúa con incertidumbre
# registrada en el estado.
MAX_INTENTOS_FOTO: int = 1


# ---------------------------------------------------------------------------
# Estado del agente
# ---------------------------------------------------------------------------

class EstadoAgente(TypedDict):
    """Estado inmutable que circula entre los nodos del grafo."""

    # ---- entradas del usuario ----
    solicitud: str                        # descripción textual del técnico
    serie_sensores: Optional[Any]         # pd.DataFrame horario con presiones
    ruta_foto: Optional[Any]              # ruta / bytes / objeto subido / PIL

    # ---- resultados de cada bloque ----
    resultado_anomalia: Optional[dict]    # salida de evaluar_anomalia()
    hallazgo_visual: Optional[dict]       # salida de analizar_inspeccion_visual()
    fragmentos_manual: Optional[list]     # lista de fragmentos de consultar_manual_mantenimiento()
    pasos_inspeccion: Optional[list]      # pasos propuestos (solo desde fragmentos, nunca inventados)

    # ---- control de flujo ----
    herramientas_llamadas: list           # nombres de funciones invocadas
    incertidumbre: float                  # 0..1 acumulada a lo largo del grafo
    aprobacion: Optional[bool]            # None=pendiente, True=aprobado, False=rechazado
    intentos_foto: int                    # cuántas fotos se han intentado analizar
    foto_previa_firma: Optional[str]      # firma de la última foto analizada
    reintento_sin_foto_nueva: bool        # True si se re-pidió foto pero no cambió
    detenido: bool                        # True si el agente se detuvo por incertidumbre alta

    # ---- trazabilidad ----
    errores: list                         # mensajes de error no fatales
    traza: list                           # [{nodo, herramienta, ms, entrada_resumen, resultado_resumen}]

    # ---- registro de orden ----
    orden_registrada: Optional[dict]      # resultado de registrar_orden_inspeccion()


# ---------------------------------------------------------------------------
# Rutas condicionales
# ---------------------------------------------------------------------------

def _ruta_tras_detectar(estado: EstadoAgente) -> str:
    """Sin anomalía → END. Con anomalía → pedir_foto."""
    ra = estado.get("resultado_anomalia") or {}
    if not ra.get("anomalia", False):
        return END
    return "pedir_foto"


def _ruta_tras_pedir_foto(estado: EstadoAgente) -> str:
    """Si en un reintento no se aportó foto nueva, evita reanalizar la misma imagen."""
    if estado.get("reintento_sin_foto_nueva", False):
        return "recuperar_manual"
    return "analizar_foto"


def _ruta_tras_analizar_foto(estado: EstadoAgente) -> str:
    """Foto evaluable → recuperar_manual.
    Foto no evaluable con intentos disponibles → pedir_foto de nuevo.
    Foto no evaluable sin más intentos → recuperar_manual con incertidumbre."""
    hv = estado.get("hallazgo_visual") or {}
    if hv.get("evaluable", False):
        return "recuperar_manual"
    intentos = estado.get("intentos_foto", 0)
    if intentos <= MAX_INTENTOS_FOTO:
        return "pedir_foto"
    return "recuperar_manual"


def _ruta_tras_proponer(estado: EstadoAgente) -> str:
    """Si el agente se detuvo por incertidumbre alta → END.
    Si no → validar_tecnico."""
    if estado.get("detenido", False):
        return END
    return "validar_tecnico"


# ---------------------------------------------------------------------------
# Compilación del grafo
# ---------------------------------------------------------------------------

def compilar_grafo():
    """Construye y compila el grafo LangGraph. Devuelve el grafo compilado."""
    g = StateGraph(EstadoAgente)

    g.add_node("ingestar_sensores",   nodo_ingestar_sensores)
    g.add_node("detectar_anomalia",   nodo_detectar_anomalia)
    g.add_node("pedir_foto",          nodo_pedir_foto)
    g.add_node("analizar_foto",       nodo_analizar_foto)
    g.add_node("recuperar_manual",    nodo_recuperar_manual)
    g.add_node("proponer_inspeccion", nodo_proponer_inspeccion)
    g.add_node("validar_tecnico",     nodo_validar_tecnico)

    g.set_entry_point("ingestar_sensores")

    g.add_edge("ingestar_sensores", "detectar_anomalia")

    g.add_conditional_edges(
        "detectar_anomalia",
        _ruta_tras_detectar,
        {"pedir_foto": "pedir_foto", END: END},
    )

    g.add_conditional_edges(
        "pedir_foto",
        _ruta_tras_pedir_foto,
        {
            "analizar_foto": "analizar_foto",
            "recuperar_manual": "recuperar_manual",
        },
    )

    g.add_conditional_edges(
        "analizar_foto",
        _ruta_tras_analizar_foto,
        {
            "recuperar_manual": "recuperar_manual",
            "pedir_foto": "pedir_foto",
        },
    )

    g.add_edge("recuperar_manual", "proponer_inspeccion")

    g.add_conditional_edges(
        "proponer_inspeccion",
        _ruta_tras_proponer,
        {"validar_tecnico": "validar_tecnico", END: END},
    )

    g.add_edge("validar_tecnico", END)

    return g.compile()
