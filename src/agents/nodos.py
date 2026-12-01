"""Bloque D · Implementación de cada nodo del grafo LangGraph.

Reglas:
- Cada nodo recibe y devuelve un dict con las claves que modifica (LangGraph
  hace el merge con el estado anterior).
- Ningún nodo lanza excepciones: los errores se registran en estado["errores"].
- Las funciones de A, B y C se importan sin modificarlas.
"""
from __future__ import annotations

import time
from typing import Any

# ---- Bloque A ----
from src.ml.sensores import evaluar_anomalia

# ---- Bloque B ----
from src.vision.inspeccion import analizar_inspeccion_visual

# ---- Bloque C ----
from src.rag.manual import consultar_manual_mantenimiento

# ---- Bloque D ----
from src.agents.registro import registrar_orden_inspeccion


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _resumen_foto(ruta: Any) -> str:
    """Devuelve una descripción corta de la foto sin volcar bytes crudos."""
    if ruta is None:
        return "sin imagen"
    if isinstance(ruta, (bytes, bytearray)):
        return f"foto: {len(ruta)} bytes"
    nombre = getattr(ruta, "name", None)
    if nombre:
        return f"foto: {str(nombre)[:60]}"
    return f"foto: {str(ruta)[:60]}"


def _firma_foto(ruta: Any) -> str:
    """Identificador ligero para detectar si cambió la foto entre intentos."""
    if ruta is None:
        return "none"
    if isinstance(ruta, (bytes, bytearray)):
        return f"bytes:{len(ruta)}:{hash(bytes(ruta))}"
    return f"obj:{type(ruta).__name__}:{str(ruta)[:120]}"


def _entrada_resumen(estado: dict) -> str:
    """Extrae un resumen corto de la entrada para la traza."""
    serie = estado.get("serie_sensores")
    if serie is not None:
        try:
            return f"serie {len(serie)} filas × {serie.shape[1]} cols"
        except Exception:
            return "serie (forma desconocida)"
    ruta = estado.get("ruta_foto")
    if ruta is not None:
        return _resumen_foto(ruta)
    return estado.get("solicitud", "")[:80]


def _agregar_traza(
    estado: dict,
    nodo: str,
    herramienta: str,
    ms: float,
    entrada_resumen: str,
    resultado_resumen: str,
) -> list:
    traza = list(estado.get("traza") or [])
    traza.append({
        "nodo": nodo,
        "herramienta": herramienta,
        "ms": round(ms, 1),
        "entrada_resumen": entrada_resumen[:120],
        "resultado_resumen": resultado_resumen[:200],
    })
    return traza


def _agregar_error(estado: dict, msg: str) -> list:
    errores = list(estado.get("errores") or [])
    errores.append(msg)
    return errores


def _agregar_herramienta(estado: dict, nombre: str) -> list:
    herr = list(estado.get("herramientas_llamadas") or [])
    herr.append(nombre)
    return herr


# ---------------------------------------------------------------------------
# NODO 1 · ingestar_sensores
# ---------------------------------------------------------------------------

def nodo_ingestar_sensores(estado: dict) -> dict:
    """Valida que la serie de sensores sea un DataFrame con suficiente historia."""
    t0 = time.perf_counter()
    serie = estado.get("serie_sensores")
    errores = list(estado.get("errores") or [])
    entrada = _entrada_resumen(estado)

    if serie is None:
        errores.append("No se proporcionó serie de sensores.")
        resumen = "serie ausente"
    else:
        try:
            import pandas as pd
            if not isinstance(serie, pd.DataFrame):
                errores.append(
                    f"La serie de sensores no es un DataFrame (tipo: {type(serie).__name__})."
                )
                resumen = "tipo inválido"
            elif len(serie) == 0:
                errores.append("La serie de sensores está vacía.")
                resumen = "serie vacía"
            else:
                horas = len(serie)
                dias = horas / 24
                resumen = f"{horas} filas ({dias:.1f} días), {serie.shape[1]} sensores"
        except Exception as exc:
            errores.append(f"Error al inspeccionar la serie: {exc}")
            resumen = "error de inspección"

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(estado, "ingestar_sensores", "—", ms, entrada, resumen)

    return {
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "ingestar_sensores"),
    }


# ---------------------------------------------------------------------------
# NODO 2 · detectar_anomalia
# ---------------------------------------------------------------------------

def nodo_detectar_anomalia(estado: dict) -> dict:
    """Llama a evaluar_anomalia() del Bloque A."""
    t0 = time.perf_counter()
    serie = estado.get("serie_sensores")
    entrada = _entrada_resumen(estado)
    errores = list(estado.get("errores") or [])

    try:
        resultado = evaluar_anomalia(serie)
    except Exception as exc:
        errores.append(f"Error en evaluar_anomalia: {exc}")
        resultado = {
            "anomalia": False,
            "puntuacion": 0.0,
            "incertidumbre": 1.0,
            "sensores_afectados": [],
            "modelo": "error",
        }

    incertidumbre = float(resultado.get("incertidumbre", 1.0))
    anomalia = resultado.get("anomalia", False)
    punt = resultado.get("puntuacion", 0.0)
    resumen = (
        f"anomalia={anomalia}, puntuacion={punt:.3f}, "
        f"incertidumbre={incertidumbre:.2f}"
    )

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(estado, "detectar_anomalia", "evaluar_anomalia()", ms, entrada, resumen)

    return {
        "resultado_anomalia": resultado,
        "incertidumbre": incertidumbre,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "evaluar_anomalia"),
    }


# ---------------------------------------------------------------------------
# NODO 3 · pedir_foto
# ---------------------------------------------------------------------------

def nodo_pedir_foto(estado: dict) -> dict:
    """Registra en la traza que se solicita una foto o detecta si no hubo foto nueva."""
    t0 = time.perf_counter()
    intentos = estado.get("intentos_foto", 0)
    ruta = estado.get("ruta_foto")
    errores = list(estado.get("errores") or [])
    incertidumbre = float(estado.get("incertidumbre", 0.0))
    foto_resumen = _resumen_foto(ruta)

    if intentos == 0:
        reintento_sin_foto_nueva = False
        resumen = "Primera solicitud de foto de inspección"
    else:
        firma_actual = _firma_foto(ruta)
        firma_previa = estado.get("foto_previa_firma")
        if ruta is None or firma_actual == firma_previa:
            reintento_sin_foto_nueva = True
            incertidumbre = min(1.0, incertidumbre + 0.15)
            resumen = (
                f"No se aportó foto nueva (intento {intentos + 1}); "
                f"se omite reanálisis (incertidumbre={incertidumbre:.2f})"
            )
            errores.append(
                "No se aportó una foto nueva tras la imagen no evaluable; "
                "se continuó el flujo con incertidumbre registrada."
            )
        else:
            reintento_sin_foto_nueva = False
            resumen = f"Re-solicitud con nueva foto (intento {intentos + 1})"

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(estado, "pedir_foto", "—", ms, foto_resumen, resumen)

    return {
        "reintento_sin_foto_nueva": reintento_sin_foto_nueva,
        "incertidumbre": incertidumbre,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "pedir_foto"),
    }


# ---------------------------------------------------------------------------
# NODO 4 · analizar_foto
# ---------------------------------------------------------------------------

def nodo_analizar_foto(estado: dict) -> dict:
    """Llama a analizar_inspeccion_visual() del Bloque B."""
    t0 = time.perf_counter()
    ruta = estado.get("ruta_foto")
    intentos = estado.get("intentos_foto", 0) + 1
    errores = list(estado.get("errores") or [])

    if ruta is None:
        hallazgo = {
            "clase": "indeterminada",
            "etiqueta": "Imagen indeterminada",
            "confianza": 0.0,
            "evaluable": False,
            "clase_modelo": None,
            "probabilidades": {},
            "umbral": None,
            "motivo": "no se proporcionó imagen",
            "modelo": "efficientnet-b0",
            "error": "No se proporcionó imagen",
        }
        errores.append("No se proporcionó imagen para analizar.")
        resumen = "sin imagen"
    else:
        try:
            hallazgo = analizar_inspeccion_visual(ruta)
        except Exception as exc:
            # analizar_inspeccion_visual nunca debería lanzar, pero por seguridad:
            hallazgo = {
                "clase": None,
                "etiqueta": None,
                "confianza": 0.0,
                "evaluable": False,
                "clase_modelo": None,
                "probabilidades": {},
                "umbral": None,
                "motivo": "error inesperado",
                "modelo": "efficientnet-b0",
                "error": str(exc),
            }
            errores.append(f"Error inesperado en analizar_inspeccion_visual: {exc}")

        if hallazgo.get("error"):
            errores.append(f"Análisis visual: {hallazgo['error']}")

        evaluable = hallazgo.get("evaluable", False)
        clase = hallazgo.get("clase", "—")
        conf = hallazgo.get("confianza", 0.0)
        motivo = hallazgo.get("motivo", "")
        resumen = (
            f"clase={clase}, confianza={conf:.2f}, evaluable={evaluable}"
            + (f", motivo={motivo}" if motivo else "")
        )

    # Actualiza la incertidumbre acumulada si la foto no es evaluable
    incertidumbre = estado.get("incertidumbre", 0.0)
    if not hallazgo.get("evaluable", False):
        # Foto no evaluable sube la incertidumbre a máximo 1.0
        incertidumbre = min(1.0, incertidumbre + 0.3)

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(
        estado, "analizar_foto", "analizar_inspeccion_visual()", ms,
        _resumen_foto(ruta),
        resumen,
    )

    return {
        "hallazgo_visual": hallazgo,
        "intentos_foto": intentos,
        "foto_previa_firma": _firma_foto(ruta),
        "incertidumbre": incertidumbre,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "analizar_inspeccion_visual"),
    }


# ---------------------------------------------------------------------------
# NODO 5 · recuperar_manual
# ---------------------------------------------------------------------------

def nodo_recuperar_manual(estado: dict) -> dict:
    """Llama a consultar_manual_mantenimiento() del Bloque C."""
    t0 = time.perf_counter()
    errores = list(estado.get("errores") or [])

    # Construye la consulta combinando solicitud + hallazgo visual
    solicitud = estado.get("solicitud", "").strip()
    hv = estado.get("hallazgo_visual") or {}
    clase_visual = hv.get("clase", "")

    if clase_visual and clase_visual not in ("indeterminada", "sin_hallazgo"):
        consulta = f"inspección de tuberías con {clase_visual}: {solicitud}"
    elif solicitud:
        consulta = solicitud
    else:
        consulta = "inspección y mantenimiento de tuberías"

    try:
        resultado_rag = consultar_manual_mantenimiento(consulta)
    except Exception as exc:
        # La función nunca debería lanzar, pero por seguridad:
        resultado_rag = {
            "hay_evidencia": False,
            "fragmentos": [],
            "metodo": "error",
            "error": str(exc),
        }
        errores.append(f"Error inesperado en consultar_manual_mantenimiento: {exc}")

    # Manejo explícito de índice ausente o sin evidencia
    error_rag = resultado_rag.get("error")
    hay_evidencia = resultado_rag.get("hay_evidencia", False)
    fragmentos = resultado_rag.get("fragmentos") or []

    if error_rag:
        errores.append(f"Manual: {error_rag}")
    if not hay_evidencia:
        errores.append(
            "Manual: no se encontró evidencia documental. "
            "El plan de inspección no incluirá pasos del manual."
        )

    n_frags = len(fragmentos)
    metodo = resultado_rag.get("metodo", "—")
    resumen = f"hay_evidencia={hay_evidencia}, {n_frags} fragmentos, método={metodo}"
    if error_rag:
        resumen += f", error={error_rag[:60]}"

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(
        estado, "recuperar_manual", "consultar_manual_mantenimiento()",
        ms, consulta[:80], resumen,
    )

    return {
        "fragmentos_manual": fragmentos,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "consultar_manual_mantenimiento"),
    }


# ---------------------------------------------------------------------------
# NODO 6 · proponer_inspeccion
# ---------------------------------------------------------------------------

# Umbral de incertidumbre importado desde grafo.py en tiempo de ejecución
# para evitar importación circular. Se reexporta aquí como constante local.
_UMBRAL_INCERTIDUMBRE: float = 0.80  # debe coincidir con grafo.UMBRAL_INCERTIDUMBRE


def _pasos_desde_fragmentos(fragmentos: list) -> list[str]:
    """Extrae oraciones de acción de los fragmentos del manual.

    Solo devuelve texto que realmente provenga de los fragmentos.
    Nunca inventa pasos.
    """
    pasos: list[str] = []
    vistos: set[str] = set()
    verbos_accion = (
        "verificar", "inspeccionar", "revisar", "comprobar", "registrar",
        "medir", "limpiar", "reemplazar", "reparar", "documentar",
        "notificar", "aislar", "cerrar", "abrir", "evaluar",
        "realizar", "ejecutar", "aplicar", "instalar", "retirar",
    )
    for f in fragmentos:
        texto = f.get("texto", "")
        cita = f.get("cita", "")
        # Divide por puntos y filtra oraciones con verbos de acción
        for oracion in texto.replace("\n", ". ").split("."):
            o = oracion.strip()
            if len(o) < 20:
                continue
            o_lower = o.lower()
            if any(v in o_lower for v in verbos_accion):
                # Normaliza para deduplicar
                clave = o_lower[:60]
                if clave not in vistos:
                    vistos.add(clave)
                    paso_con_cita = f"{o}. *(Fuente: {cita})*" if cita else o
                    pasos.append(paso_con_cita)
            if len(pasos) >= 8:
                break
        if len(pasos) >= 8:
            break
    return pasos


def nodo_proponer_inspeccion(estado: dict) -> dict:
    """Genera el plan de inspección desde los fragmentos del manual.

    Si la incertidumbre supera UMBRAL_INCERTIDUMBRE, el nodo se detiene
    y registra el motivo sin proponer pasos.
    """
    t0 = time.perf_counter()
    errores = list(estado.get("errores") or [])
    incertidumbre = estado.get("incertidumbre", 0.0)

    # ¿Incertidumbre demasiado alta?
    if incertidumbre > _UMBRAL_INCERTIDUMBRE:
        motivo = (
            f"Incertidumbre acumulada ({incertidumbre:.2f}) supera el umbral "
            f"({_UMBRAL_INCERTIDUMBRE}). No se propone inspección para evitar "
            "falsos positivos. Proporcione una serie más larga o una foto de mejor calidad."
        )
        errores.append(motivo)
        ms = (time.perf_counter() - t0) * 1000
        traza = _agregar_traza(
            estado, "proponer_inspeccion", "—", ms,
            f"incertidumbre={incertidumbre:.2f}", "DETENIDO por incertidumbre alta",
        )
        return {
            "pasos_inspeccion": [],
            "detenido": True,
            "errores": errores,
            "traza": traza,
            "herramientas_llamadas": _agregar_herramienta(estado, "proponer_inspeccion"),
        }

    fragmentos = estado.get("fragmentos_manual") or []
    pasos = _pasos_desde_fragmentos(fragmentos)

    if not pasos:
        pasos = []
        errores.append(
            "No se encontraron pasos de inspección en el manual. "
            "El técnico debe consultar los procedimientos de su EPS."
        )
        resumen = "sin pasos (sin fragmentos o sin verbos de acción)"
    else:
        resumen = f"{len(pasos)} pasos extraídos de {len(fragmentos)} fragmentos"

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(
        estado, "proponer_inspeccion", "_pasos_desde_fragmentos()", ms,
        f"{len(fragmentos)} fragmentos", resumen,
    )

    return {
        "pasos_inspeccion": pasos,
        "detenido": False,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "proponer_inspeccion"),
    }


# ---------------------------------------------------------------------------
# NODO 7 · validar_tecnico
# ---------------------------------------------------------------------------

def nodo_validar_tecnico(estado: dict) -> dict:
    """Registra la orden de inspección si el técnico aprobó.

    La aprobación real la gestiona la UI de Streamlit (session_state).
    Este nodo solo registra si aprobacion=True.
    """
    t0 = time.perf_counter()
    aprobacion = estado.get("aprobacion")
    errores = list(estado.get("errores") or [])
    orden: dict | None = None

    if aprobacion is True:
        try:
            ra = estado.get("resultado_anomalia") or {}
            hv = estado.get("hallazgo_visual") or {}
            fragmentos = estado.get("fragmentos_manual") or []
            citas = list({f.get("cita", "") for f in fragmentos if f.get("cita")})
            orden = registrar_orden_inspeccion(
                solicitud=estado.get("solicitud", ""),
                sensores_afectados=ra.get("sensores_afectados") or [],
                hallazgo_visual=hv.get("etiqueta") or hv.get("clase"),
                pasos=estado.get("pasos_inspeccion") or [],
                fuentes=citas,
                puntuacion_anomalia=float(ra.get("puntuacion", 0.0)),
                confianza_visual=hv.get("confianza"),
                aprobado=True,
            )
            resumen = f"Orden registrada: {orden.get('id', '—')}"
        except Exception as exc:
            errores.append(f"Error al registrar orden: {exc}")
            resumen = f"Error al registrar: {exc}"
    elif aprobacion is False:
        resumen = "Orden rechazada por el técnico"
    else:
        resumen = "Esperando decisión del técnico"

    ms = (time.perf_counter() - t0) * 1000
    traza = _agregar_traza(
        estado, "validar_tecnico", "registrar_orden_inspeccion()" if aprobacion else "—",
        ms, f"aprobacion={aprobacion}", resumen,
    )

    return {
        "orden_registrada": orden,
        "errores": errores,
        "traza": traza,
        "herramientas_llamadas": _agregar_herramienta(estado, "validar_tecnico"),
    }
