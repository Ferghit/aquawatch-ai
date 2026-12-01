"""Bloque D · Agente e Integración — AquaWatch AI.

Página Streamlit que ejecuta el grafo LangGraph, muestra la traza
por nodo, permite aprobar/rechazar la orden de inspección y descarga
el reporte Markdown.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Asegura que la raíz del proyecto esté en sys.path
AQUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI))

import streamlit as st
import pandas as pd

import ui

# ---- imports del Bloque D ----
from src.agents.grafo import compilar_grafo, UMBRAL_INCERTIDUMBRE, MAX_INTENTOS_FOTO, EstadoAgente
from src.agents.escenarios import escenario_a_serie_anomalia, escenario_b_foto, escenario_c_manual
from src.agents.reporte import generar_reporte_md
from src.agents.registro import registrar_orden_inspeccion

ui.preparar("Bloque D · Agente", "🤖")
ui.hero(
    "Bloque D · Agente e Integración",
    "Detecta anomalías, analiza fotos e inspecciona el manual para proponer "
    "una orden de inspección con validación del técnico.",
    "PERSONA 4 · LANGGRAPH · BATTLEDIM + VISIÓN + RAG",
)

# ---------------------------------------------------------------------------
# Inicialización del session_state
# ---------------------------------------------------------------------------
_DEFAULTS: dict = {
    "estado_agente": None,       # dict con el estado final del grafo
    "grafo_ejecutado": False,
    "aprobacion": None,          # None / True / False
    "orden_guardada": None,
    "serie_escenario": None,     # DataFrame cargado por escenario A
    "foto_escenario": None,      # ruta de foto de escenario B
    "solicitud_previa": "",
    "chk_usar_serie_a": False,
    "chk_usar_foto_b": False,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _cargar_serie_a() -> dict:
    """Carga la serie del escenario A en session_state y activa su checkbox."""
    esc_a = escenario_a_serie_anomalia()
    if not esc_a["error"]:
        st.session_state.serie_escenario = esc_a["serie"]
        st.session_state.chk_usar_serie_a = True
    return esc_a


def _indice_manual_disponible() -> bool:
    """Indica si el índice local del manual (Bloque C) ya fue construido."""
    return (AQUI / "data" / "manuales" / "indice" / "tfidf.joblib").is_file()

# ---------------------------------------------------------------------------
# Escenarios precargados
# ---------------------------------------------------------------------------
st.markdown("### ⚡ Escenarios precargados")
st.caption(
    "Carga automáticamente los datos de cada escenario en el formulario. "
    "Después pulsa **Ejecutar agente**."
)
col_a, col_b, col_c = st.columns(3)

with col_a:
    if st.button("📈 A · Fuga real 2019", use_container_width=True):
        esc = _cargar_serie_a()
        if esc["error"]:
            st.warning(f"⚠️ {esc['info']}")
        else:
            st.session_state.foto_escenario = None
            st.session_state.chk_usar_foto_b = False
            st.session_state.solicitud_previa = esc["solicitud"]
            st.success(esc["descripcion"])
            st.caption(esc.get("info", ""))

with col_b:
    if st.button("📷 B · Foto de inspección", use_container_width=True):
        esc_a = _cargar_serie_a()
        esc = escenario_b_foto()
        st.session_state.solicitud_previa = esc["solicitud"]
        if esc_a["error"]:
            st.warning(f"⚠️ No se pudo cargar la serie de sensores: {esc_a['info']}")
        if esc["error"]:
            st.session_state.foto_escenario = None
            st.session_state.chk_usar_foto_b = False
            st.warning(
                f"⚠️ {esc['info']} "
                "Puedes subir una foto manualmente en el formulario; "
                "la serie de sensores del Escenario A ya quedó activada."
            )
        else:
            st.session_state.foto_escenario = esc["ruta"]
            st.session_state.chk_usar_foto_b = True
            st.success(esc["descripcion"])
            st.caption(esc.get("info", ""))

with col_c:
    if st.button("📚 C · Plan con cita del manual", use_container_width=True):
        esc_a = _cargar_serie_a()
        esc = escenario_c_manual()
        st.session_state.solicitud_previa = esc["solicitud"]
        st.session_state.foto_escenario = None
        st.session_state.chk_usar_foto_b = False
        if esc_a["error"]:
            st.warning(f"⚠️ No se pudo cargar la serie de sensores: {esc_a['info']}")
        if not _indice_manual_disponible():
            st.warning(
                "⚠️ Falta el índice del manual (`data/manuales/indice/tfidf.joblib`). "
                "Coloca los PDFs en `data/manuales/originales/` y ejecuta "
                "`python -m src.rag.indexar`. El agente igual correrá sin romperse."
            )
        else:
            st.info(esc["descripcion"])
            st.caption(esc.get("info", ""))

st.divider()

# ---------------------------------------------------------------------------
# Formulario de solicitud
# ---------------------------------------------------------------------------
st.markdown("### 📋 Formulario de solicitud")

with st.form("formulario_agente"):
    solicitud = st.text_area(
        "Descripción de la solicitud",
        value=st.session_state.solicitud_previa,
        height=90,
        placeholder="Ej: Baja presión en sector norte, posible fuga en zona p523...",
        help="Describe la situación. El agente usará esto para consultar el manual.",
    )

    foto_subida = st.file_uploader(
        "Foto de inspección (opcional)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Sube una foto de la instalación. Si no hay foto, el agente trabajará solo con los sensores.",
    )

    _col1, _col2 = st.columns(2)
    with _col1:
        usar_serie_escenario = st.checkbox(
            "Usar serie de sensores del Escenario A",
            key="chk_usar_serie_a",
            help="Activa esta opción si ya cargaste el Escenario A, B o C.",
        )
    with _col2:
        usar_foto_escenario = st.checkbox(
            "Usar foto del Escenario B",
            key="chk_usar_foto_b",
            help="Activa esta opción si ya cargaste el Escenario B.",
        )

    ejecutar = st.form_submit_button("🤖 Ejecutar agente", use_container_width=True)

# ---------------------------------------------------------------------------
# Ejecución del grafo
# ---------------------------------------------------------------------------
if ejecutar:
    # Resetear estado anterior
    st.session_state.grafo_ejecutado = False
    st.session_state.aprobacion = None
    st.session_state.orden_guardada = None
    st.session_state.estado_agente = None

    # Determinar serie
    serie: pd.DataFrame | None = None
    if usar_serie_escenario and st.session_state.serie_escenario is not None:
        serie = st.session_state.serie_escenario
    # (si no se usa el escenario, serie queda en None;
    #  evaluar_anomalia devolverá anomalía=False, incertidumbre=1.0)

    # Determinar foto
    ruta_foto = None
    if foto_subida is not None:
        ruta_foto = foto_subida.getvalue()  # bytes, idéntico al Bloque B
    elif usar_foto_escenario and st.session_state.foto_escenario is not None:
        ruta_foto = st.session_state.foto_escenario

    # Estado inicial
    estado_inicial: EstadoAgente = {
        "solicitud": solicitud.strip() or "Inspección general",
        "serie_sensores": serie,
        "ruta_foto": ruta_foto,
        "resultado_anomalia": None,
        "hallazgo_visual": None,
        "fragmentos_manual": None,
        "pasos_inspeccion": None,
        "herramientas_llamadas": [],
        "incertidumbre": 0.0,
        "aprobacion": None,
        "intentos_foto": 0,
        "foto_previa_firma": None,
        "reintento_sin_foto_nueva": False,
        "detenido": False,
        "errores": [],
        "traza": [],
        "orden_registrada": None,
    }

    with st.spinner("Ejecutando el agente…"):
        try:
            grafo = compilar_grafo()
            estado_final = grafo.invoke(estado_inicial)
        except Exception as exc:
            st.error(f"❌ Error al ejecutar el grafo: {exc}")
            estado_final = {**estado_inicial, "errores": [str(exc)], "traza": []}

    st.session_state.estado_agente = estado_final
    st.session_state.grafo_ejecutado = True

# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
if st.session_state.grafo_ejecutado and st.session_state.estado_agente:
    est = st.session_state.estado_agente
    st.divider()
    st.markdown("## 📊 Resultado del Agente")

    # --- KPIs ---
    ra = est.get("resultado_anomalia") or {}
    hv = est.get("hallazgo_visual") or {}
    frags = est.get("fragmentos_manual") or []
    pasos = est.get("pasos_inspeccion") or []
    errores = est.get("errores") or []

    hay_serie = est.get("serie_sensores") is not None
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        anomalia = ra.get("anomalia", False)
        if not hay_serie:
            ui.kpi("Anomalía", "Sin datos", "Sin serie de sensores")
        else:
            ui.kpi(
                "Anomalía",
                "🔴 Sí" if anomalia else "🟢 No",
                f"Puntuación: {ra.get('puntuacion', 0):.3f}",
            )
    with k2:
        ui.kpi(
            "Incertidumbre",
            f"{est.get('incertidumbre', 0):.2f}",
            f"Umbral: {UMBRAL_INCERTIDUMBRE}",
        )
    with k3:
        ui.kpi(
            "Hallazgo visual",
            hv.get("etiqueta") or hv.get("clase") or "—",
            f"Confianza: {hv.get('confianza', 0):.1%}" if hv else "Sin foto",
        )
    with k4:
        ui.kpi(
            "Pasos propuestos",
            str(len(pasos)),
            f"{len(frags)} fragmentos del manual",
        )

    # --- Alerta de anomalía ---
    if not hay_serie:
        st.markdown("### ℹ️ Sin datos de sensores")
        st.info(
            "No se cargó ninguna serie de sensores. "
            "Usa uno de los escenarios precargados (A, B o C) para analizar presiones."
        )
    elif anomalia:
        st.markdown("### 🔔 Anomalía detectada")
        afect = ra.get("sensores_afectados") or []
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            ui.tarjeta(
                "Resultado del modelo",
                f"Puntuación: <b>{ra.get('puntuacion', 0):.4f}</b> · "
                f"Incertidumbre: <b>{ra.get('incertidumbre', 1):.2f}</b> · "
                f"Modelo: {ra.get('modelo', '—')}",
            )
        with col_r2:
            ui.tarjeta(
                "Sensores afectados",
                ", ".join(afect) if afect else "Ninguno identificado",
            )
    else:
        st.markdown("### ✅ Sin anomalía")
        st.info(
            "No se detectó anomalía en la serie de sensores. "
            "El flujo termina aquí a menos que la incertidumbre sea alta."
        )

    # --- Hallazgo visual ---
    if hv:
        st.markdown("### 📷 Hallazgo visual")
        if hv.get("evaluable"):
            probs = hv.get("probabilidades") or {}
            col_hv1, col_hv2 = st.columns(2)
            with col_hv1:
                ui.tarjeta(
                    "Clasificación",
                    f"<b>{hv.get('etiqueta', hv.get('clase'))}</b> · "
                    f"Confianza: {hv.get('confianza', 0):.1%} · "
                    f"Modelo: {hv.get('modelo', '—')}",
                )
            with col_hv2:
                if probs:
                    prob_str = " · ".join(f"{c}: {p:.1%}" for c, p in probs.items())
                    ui.tarjeta("Probabilidades por clase", prob_str)
        else:
            motivo = hv.get("motivo") or hv.get("error") or "desconocido"
            st.warning(
                f"⚠️ Imagen **no evaluable**: {motivo}. "
                "Se continuó el flujo registrando la incertidumbre."
            )

    # --- Plan de inspección ---
    if pasos:
        st.markdown("### 🔧 Plan de inspección propuesto")
        st.caption("Pasos extraídos exclusivamente del manual de mantenimiento. No se inventaron pasos.")
        for i, paso in enumerate(pasos, 1):
            st.markdown(f"**{i}.** {paso}")
    elif anomalia:
        st.markdown("### 🔧 Plan de inspección")
        if not _indice_manual_disponible():
            st.warning(
                "⚠️ Falta el índice del manual (`data/manuales/indice/tfidf.joblib`). "
                "Coloca los PDFs en `data/manuales/originales/` y ejecuta "
                "`python -m src.rag.indexar` para habilitar las recomendaciones con cita."
            )
        else:
            st.warning(
                "No se pudo generar un plan de inspección desde el manual. "
                "Consulte los procedimientos de su EPS."
            )

    # --- Fragmentos del manual ---
    if frags:
        with st.expander(f"📚 Fragmentos recuperados del manual ({len(frags)})", expanded=False):
            for f in frags:
                st.markdown(f"**{f.get('cita', 'Sin cita')}**")
                texto = f.get("texto", "")
                st.markdown(f"> {texto[:500]}{'…' if len(texto) > 500 else ''}")
                st.divider()

    # --- Detenido por incertidumbre ---
    if est.get("detenido"):
        st.error(
            f"🛑 El agente se detuvo porque la incertidumbre acumulada "
            f"({est.get('incertidumbre', 0):.2f}) superó el umbral "
            f"({UMBRAL_INCERTIDUMBRE}). No se propone inspección para evitar "
            "falsos positivos. Proporcione una serie más larga o una foto de mejor calidad."
        )

    # --- Errores del flujo ---
    if errores:
        with st.expander(f"⚠️ Advertencias del agente ({len(errores)})", expanded=False):
            for e in errores:
                st.warning(e)

    # --- Traza por nodo ---
    st.markdown("### 🔍 Traza de ejecución")
    traza = est.get("traza") or []
    if traza:
        cols_traza = ["nodo", "herramienta", "ms", "entrada_resumen", "resultado_resumen"]
        df_traza = pd.DataFrame(traza)[cols_traza]
        df_traza.columns = ["Nodo", "Herramienta", "Tiempo (ms)", "Entrada", "Resultado"]
        st.dataframe(df_traza, use_container_width=True, hide_index=True)
    else:
        st.info("No hay traza disponible.")

    # ---------------------------------------------------------------------------
    # Validación del técnico
    # ---------------------------------------------------------------------------
    if anomalia and not est.get("detenido"):
        st.divider()
        st.markdown("### ✅ Validación del técnico")
        st.info(
            "Revisa el plan de inspección y decide si generar la orden. "
            "Esta acción se registra en simulación (no escribe en ningún sistema real)."
        )

        col_ap, col_rech, _ = st.columns([1, 1, 2])
        aprobacion_actual = st.session_state.aprobacion

        with col_ap:
            if st.button(
                "✅ Aprobar orden",
                use_container_width=True,
                disabled=(aprobacion_actual is not None),
            ):
                st.session_state.aprobacion = True

        with col_rech:
            if st.button(
                "❌ Rechazar orden",
                use_container_width=True,
                disabled=(aprobacion_actual is not None),
            ):
                st.session_state.aprobacion = False

        # Procesar decisión
        if st.session_state.aprobacion is True and st.session_state.orden_guardada is None:
            ra2 = est.get("resultado_anomalia") or {}
            hv2 = est.get("hallazgo_visual") or {}
            frags2 = est.get("fragmentos_manual") or []
            citas = list({f.get("cita", "") for f in frags2 if f.get("cita")})
            orden = registrar_orden_inspeccion(
                solicitud=est.get("solicitud", ""),
                sensores_afectados=ra2.get("sensores_afectados") or [],
                hallazgo_visual=hv2.get("etiqueta") or hv2.get("clase"),
                pasos=est.get("pasos_inspeccion") or [],
                fuentes=citas,
                puntuacion_anomalia=float(ra2.get("puntuacion", 0.0)),
                confianza_visual=hv2.get("confianza"),
                aprobado=True,
            )
            st.session_state.orden_guardada = orden
            st.success(
                f"✅ **Orden registrada en simulación** — ID: `{orden.get('id', '—')}`. "
                "Guardada en `outputs/ordenes.json`."
            )

        elif st.session_state.aprobacion is False:
            st.warning("❌ Orden rechazada por el técnico. No se registró ninguna acción.")

    # ---------------------------------------------------------------------------
    # Descarga del reporte
    # ---------------------------------------------------------------------------
    st.divider()
    st.markdown("### 📥 Reporte descargable")

    # Enriquecer el estado con la aprobación para el reporte
    estado_para_reporte = dict(est)
    estado_para_reporte["aprobacion"] = st.session_state.aprobacion

    md = generar_reporte_md(estado_para_reporte)
    st.download_button(
        label="⬇️ Descargar reporte Markdown",
        data=md.encode("utf-8"),
        file_name="aquawatch_reporte_inspeccion.md",
        mime="text/markdown",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Pie de página
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"AquaWatch AI · Grupo 05 · UNT 2026-II · Bloque D (Persona 4) · "
    f"LangGraph · Red simulada BattLeDIM (L-Town). "
    f"Umbral de incertidumbre: {UMBRAL_INCERTIDUMBRE} · "
    f"Máx. intentos de foto: {MAX_INTENTOS_FOTO}."
)
