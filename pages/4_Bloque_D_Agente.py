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
    "explicacion_foto": None,    # Grad-CAM de la foto analizada (Bloque B)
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


def _explicar_foto_seguro(ruta, clase):
    """Grad-CAM de la foto; si torch o los pesos no están disponibles, la página sigue funcionando."""
    if ruta is None:
        return None
    try:
        from src.vision.explicar import explicar_foto
        return explicar_foto(ruta, clase)
    except Exception as exc:  # pragma: no cover - defensivo
        return {"error": f"Explicación visual no disponible: {exc}"}


def _esperado_vs_real(serie: pd.DataFrame, sensor: str, dias: int = 7) -> pd.DataFrame:
    """Presión real y presión esperada (mediana de la misma hora en los 14 días previos) del sensor."""
    from src.ml.sensores import residuo_por_franja
    x = serie[[sensor]].astype(float)
    esperado = x[sensor] - residuo_por_franja(x)[sensor]
    tabla = pd.DataFrame({"Real": x[sensor], "Esperado": esperado}).dropna()
    return tabla.iloc[-24 * dias:]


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
    st.session_state.explicacion_foto = None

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
    _hv = (estado_final or {}).get("hallazgo_visual") or {}
    st.session_state.explicacion_foto = _explicar_foto_seguro(
        ruta_foto if _hv else None, _hv.get("clase_modelo")
    )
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

    # --- Detenido por incertidumbre ---
    if est.get("detenido"):
        st.error(
            f"🛑 El agente se detuvo porque la incertidumbre acumulada "
            f"({est.get('incertidumbre', 0):.2f}) superó el umbral "
            f"({UMBRAL_INCERTIDUMBRE}). No se propone inspección para evitar "
            "falsos positivos. Proporcione una serie más larga o una foto de mejor calidad."
        )

    tab_sens, tab_foto, tab_plan, tab_traza, tab_val = st.tabs(
        ["📈 Sensores", "📷 Foto y lectura conjunta", "🔧 Plan de inspección", "🔍 Traza", "✅ Validación y reporte"]
    )

    with tab_sens:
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
            serie_s = est.get("serie_sensores")
            if afect and isinstance(serie_s, pd.DataFrame):
                sel = [c for c in afect if c in serie_s.columns]
                if sel:
                    sensor = st.selectbox(
                        "Ver sensor afectado (presión real vs. esperada)", sel, key="sel_sensor_afectado"
                    )
                    try:
                        import altair as alt
                        tabla = _esperado_vs_real(serie_s, sensor, dias=4)
                        largo = tabla.reset_index().melt(
                            id_vars=tabla.index.name or "index", var_name="Serie", value_name="Presión (m)"
                        )
                        largo = largo.rename(columns={tabla.index.name or "index": "Hora"})
                        st.altair_chart(
                            alt.Chart(largo).mark_line().encode(
                                x=alt.X("Hora:T", title=None),
                                y=alt.Y("Presión (m):Q", scale=alt.Scale(zero=False)),
                                color=alt.Color("Serie:N", scale=alt.Scale(
                                    domain=["Real", "Esperado"], range=["#d9480f", "#0b7285"])),
                                strokeDash=alt.StrokeDash("Serie:N", legend=None, scale=alt.Scale(
                                    domain=["Real", "Esperado"], range=[[1, 0], [5, 4]])),
                            ).properties(height=240),
                            use_container_width=True,
                        )
                        st.caption(
                            "Últimos 4 días de la ventana (naranja = **Real**, azul punteado = **Esperado**). **Esperado** = mediana de la misma hora en los 14 días "
                            "previos (con 2 días de separación). Una caída sostenida de **Real** bajo **Esperado** "
                            "es lo que el modelo toma como señal de fuga; indica dónde mirar, no confirma la fuga."
                        )
                    except Exception as exc:
                        st.caption(f"No se pudo graficar el sensor: {exc}")
        else:
            st.markdown("### ✅ Sin anomalía")
            st.info(
                "No se detectó anomalía en la serie de sensores. "
                "El flujo termina aquí a menos que la incertidumbre sea alta."
            )

    with tab_foto:
        # --- Hallazgo visual ---
        if hv:
            st.markdown("### 📷 Hallazgo visual")
            exp = st.session_state.get("explicacion_foto") or {}
            probs = hv.get("probabilidades") or {}
            evaluable = bool(hv.get("evaluable"))
            sin_foto = est.get("ruta_foto") is None
            clase_hv = hv.get("clase")
            hay_mapa = bool(exp.get("superpuesta") is not None and not exp.get("error"))

            col_img, col_info = st.columns([3, 2])
            with col_img:
                if hay_mapa:
                    c1, c2 = st.columns(2)
                    c1.image(exp["original"], caption="Foto analizada", use_container_width=True)
                    c2.image(
                        exp["superpuesta"],
                        caption="Zona que más influyó en la decisión (rojo = más influencia)",
                        use_container_width=True,
                    )
                elif exp.get("original") is not None:
                    st.image(exp["original"], caption="Foto analizada", use_container_width=True)
                else:
                    st.caption("No hay vista previa de la foto disponible.")
            with col_info:
                if evaluable:
                    ui.tarjeta(
                        "Clasificación",
                        f"<b>{hv.get('etiqueta', clase_hv)}</b> · Confianza: {hv.get('confianza', 0):.1%} · "
                        f"Modelo: {hv.get('modelo', '—')}",
                    )
                else:
                    motivo = hv.get("motivo") or hv.get("error") or "desconocido"
                    st.warning(f"⚠️ Imagen **no evaluable**: {motivo}. Se continuó el flujo registrando la incertidumbre.")
                if probs:
                    st.markdown("**Probabilidades por clase**")
                    etiquetas = {
                        "corrosion": "Corrosión", "humedad": "Humedad",
                        "sin_hallazgo": "Sin hallazgo", "indeterminada": "Indeterminada",
                    }
                    for c, p in sorted(probs.items(), key=lambda kv: -kv[1]):
                        st.progress(float(p), text=f"{etiquetas.get(c, c)} · {p:.1%}")

            if hay_mapa and evaluable and clase_hv in ("corrosion", "humedad"):
                st.caption(
                    f"📍 La zona resaltada se concentra en la **{exp.get('zona')}** "
                    f"(≈{(exp.get('cobertura') or 0):.0%} de la foto con influencia alta). "
                    "Es una **zona de influencia aproximada** del clasificador, no un recuadro exacto del daño: "
                    "el modelo clasifica la foto completa y no fue entrenado para localizar. "
                    "Confirmar siempre en sitio."
                )
            elif hay_mapa and evaluable and clase_hv == "sin_hallazgo":
                st.caption(
                    "El modelo no encontró corrosión ni humedad visibles. El mapa solo muestra qué parte de la foto "
                    "usó para llegar a esa conclusión; no marca ningún daño."
                )
            elif not evaluable and not sin_foto:
                motivo = hv.get("motivo")
                if motivo == "imagen indeterminada":
                    consejo = (
                        "La foto parece borrosa, oscura, lejana o sin tubería visible. Toma otra con buena luz, "
                        "enfocada y a 30–50 cm de la zona sospechosa, con la tubería ocupando gran parte del encuadre."
                    )
                elif motivo == "confianza baja":
                    consejo = (
                        "El modelo dudó entre varias clases. Prueba otro ángulo o más cerca de la zona, "
                        "sin reflejos ni sombras fuertes."
                    )
                else:
                    consejo = "No se pudo leer la imagen. Verifica que sea JPG/PNG válido y vuelve a subirla."
                st.info(f"💡 **Cómo mejorar la foto:** {consejo}")
            if sin_foto:
                st.caption("No se aportó foto: el agente trabajó solo con la serie de sensores.")
            if exp.get("error"):
                st.caption(f"ℹ️ {exp['error']}")

        # --- Lectura conjunta sensores + foto ---
        if hay_serie and (hv or anomalia):
            hallazgo = bool(hv and hv.get("evaluable") and hv.get("clase") in ("corrosion", "humedad"))
            sano = bool(hv and hv.get("evaluable") and hv.get("clase") == "sin_hallazgo")
            sin_foto_valida = bool(hv) and not hv.get("evaluable") and est.get("ruta_foto") is not None
            afect_txt = ", ".join((ra.get("sensores_afectados") or [])[:3]) or "los sensores marcados"
            mensaje = None
            if anomalia and hallazgo:
                mensaje = ("success", (
                    f"**Evidencia coincidente.** Los sensores ({afect_txt}) señalan una caída de presión y la foto "
                    f"muestra **{hv.get('etiqueta', '').lower()}**. Prioridad alta de inspección en sitio. "
                    "Ojo: la foto no prueba que ese daño sea la causa de la caída."
                ))
            elif anomalia and sano:
                mensaje = ("warning", (
                    "**Evidencia que no coincide.** Los sensores marcan anomalía pero la foto no muestra daño visible. "
                    "Una fuga enterrada o interna puede no verse en superficie: no se descarta; "
                    "revisar otra zona o inspeccionar cerca de los sensores afectados."
                ))
            elif anomalia and sin_foto_valida:
                mensaje = ("info", (
                    "Hay anomalía en sensores pero la foto no fue evaluable. "
                    "La decisión se apoya solo en la serie; conviene aportar otra foto."
                ))
            elif anomalia:
                mensaje = ("info", "Anomalía en sensores sin foto de apoyo: se propone inspección guiada por el manual.")
            elif hallazgo:
                mensaje = ("info", (
                    f"La foto muestra **{hv.get('etiqueta', '').lower()}** pero los sensores no detectan anomalía. "
                    "Puede ser un daño superficial o incipiente: programar inspección rutinaria, sin urgencia hidráulica."
                ))
            if mensaje:
                st.markdown("### 🔗 Lectura conjunta: sensores + foto")
                getattr(st, mensaje[0])(mensaje[1])

    with tab_plan:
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

    with tab_traza:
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

    with tab_val:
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
