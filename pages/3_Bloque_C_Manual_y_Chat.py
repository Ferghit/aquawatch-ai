import json
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import ui
from src.rag.evaluar import SALIDA, evaluar
from src.rag.indexar import construir_indice
from src.rag.manual import responder_con_manual

load_dotenv()
ui.preparar("Bloque C - Manual y chat", icono="📚")
ui.hero(
    "Bloque C · Manual y chat",
    "Consulta los manuales disponibles y revisa las páginas que respaldan cada respuesta. Puedes dejar vacíos los datos que no conozcas.",
    "RAG DOCUMENTAL",
)

with st.expander("Datos del caso (opcionales)", expanded=False):
    st.caption("Si no tienes una medición o no has revisado una foto, selecciona la opción que lo indique. El chat no completará esos datos por su cuenta.")
    zona = st.selectbox(
        "Instalación, distrito o zona",
        ["No especificada", "Trujillo", "La Esperanza", "El Porvenir", "Florencia de Mora", "Víctor Larco", "Otra zona"],
        help="Elige la referencia más cercana. Si no sabes la zona exacta, deja ‘No especificada’.",
    )
    zona_otra = st.text_input("Escribe la zona", placeholder="Ej. sector, urbanización o componente") if zona == "Otra zona" else ""

    modo_mediciones = st.selectbox(
        "¿Tienes mediciones de sensores?",
        ["No tengo mediciones a mano", "Sí, quiero agregarlas"],
        help="Las mediciones son opcionales. Si las agregas, incluye valor, unidad y fecha si los conoces.",
    )
    mediciones = []
    if modo_mediciones == "Sí, quiero agregarlas":
        tipos_medicion = st.multiselect(
            "Selecciona qué lecturas tienes",
            ["Presión media (m)", "Caudal (m³/h)"],
            help="Son las variables que muestra el Bloque A. La red de BattLeDIM es simulada; no la presentes como medición real de SEDALIB.",
        )
        origen_medicion = st.selectbox(
            "Origen de las lecturas",
            ["No especificado", "Bloque A · red simulada", "Medición de campo"],
            help="Elige ‘Medición de campo’ solo si una persona obtuvo la lectura en una instalación real.",
        )
        if tipos_medicion:
            lectura_cols = st.columns(len(tipos_medicion))
            for col, tipo in zip(lectura_cols, tipos_medicion):
                unidad = "m" if tipo.startswith("Presión") else "m³/h"
                with col:
                    valor = st.number_input(
                        tipo,
                        value=None,
                        step=0.1,
                        placeholder="Ingresa el valor",
                        help="Déjalo vacío si no conoces la lectura. No se enviará ningún valor por defecto.",
                    )
                    if valor is not None:
                        mediciones.append(f"{tipo}: {valor:g} {unidad} (origen: {origen_medicion})")
            fecha_medicion = st.text_input("Fecha de la lectura (opcional)", placeholder="Ej. 25/11/2026")
            if fecha_medicion.strip():
                mediciones = [f"{lectura}; fecha: {fecha_medicion.strip()}" for lectura in mediciones]
        else:
            st.info("Selecciona presión o caudal para ingresar una lectura.")

    modo_visual = st.selectbox(
        "¿Qué observación visual del Bloque B tienes?",
        ["Aún no revisé una imagen", "Sin hallazgo visible", "Corrosión visible", "Humedad visible", "Imagen no evaluable", "Otro hallazgo"],
        help="Opciones alineadas con las clases del Bloque B. Una fotografía no confirma por sí sola una fuga subterránea.",
    )
    hallazgos = ["Sin hallazgo visual reportado"] if modo_visual == "Sin hallazgo visible" else []
    if modo_visual not in ("Aún no revisé una imagen", "Sin hallazgo visible"):
        ubicacion_visual = st.selectbox(
            "¿Dónde se observa?",
            ["No especificado", "Tubería", "Unión", "Válvula", "Pavimento o suelo", "Otro lugar"],
        )
        etiqueta_visual = modo_visual
        if modo_visual == "Otro hallazgo":
            etiqueta_visual = st.text_input("Describe la señal", placeholder="Ej. mancha, deformación o pieza suelta")
        elif modo_visual == "Imagen no evaluable":
            etiqueta_visual = st.selectbox("¿Por qué no se pudo evaluar?", ["Borrosa", "Oscura", "Obstruida", "No estoy seguro"])
        if etiqueta_visual:
            hallazgos.append(f"{etiqueta_visual}; ubicación: {ubicacion_visual}")

with st.expander("Preparar o actualizar el índice documental"):
    st.caption("La búsqueda de documentos usa TF-IDF local. Las respuestas redactadas usan Groq si GROQ_API_KEY está configurada; si no, se muestran los fragmentos y sus citas.")
    if st.button("Actualizar índice local", type="secondary"):
        with st.spinner("Extrayendo documentos y preparando el índice…"):
            informe = construir_indice(con_embeddings=False, reextraer=True)
        st.success(f"Índice actualizado: {informe['fragmentos']} fragmentos y {informe['terminos_tfidf']} términos.")

tab_chat, tab_eval = st.tabs(["Consultar manual", "Evaluación del RAG"])


def mostrar_respuesta(respuesta):
    st.markdown(respuesta.get("respuesta", "No hay respuesta disponible."))
    campos = [
        ("Instalación", respuesta.get("instalacion")),
        ("Nivel de alerta", respuesta.get("nivel_alerta")),
        ("Mediciones", respuesta.get("mediciones_relevantes")),
        ("Hallazgos visuales", respuesta.get("hallazgos_visuales")),
        ("Pasos de inspección", respuesta.get("pasos_inspeccion")),
    ]
    for etiqueta, valor in campos:
        if valor and valor not in ([], "No especificada", "informativo"):
            with st.expander(etiqueta):
                if isinstance(valor, list):
                    for item in valor:
                        st.markdown(f"- {item}")
                else:
                    st.write(valor)
    recuperacion = respuesta.get("recuperacion", {})
    st.caption(f"Búsqueda: {recuperacion.get('metodo', 'sin índice')}")
    if recuperacion.get("error"):
        st.warning(recuperacion["error"])
    fuentes = respuesta.get("fuentes", [])
    if fuentes:
        st.markdown("**Fuentes citadas**")
        for fuente in fuentes:
            st.markdown(f"- {fuente}")
    fragmentos = recuperacion.get("fragmentos", [])
    if fragmentos:
        with st.expander(f"Ver {len(fragmentos)} fragmentos recuperados"):
            for fragmento in fragmentos:
                st.markdown(f"**{fragmento['cita']}** · similitud {fragmento['puntaje']:.3f}")
                st.write(fragmento["texto"])
                st.markdown(f"[Abrir fuente]({fragmento['url']})")
                st.divider()


with tab_chat:
    st.subheader("¿Qué quieres consultar?")
    ejemplos = {
        "Elige un ejemplo (opcional)": "",
        "Operación de válvulas": "Según EMAPA HVCA, ¿cómo deben quedar las válvulas de compuerta después de operarlas?",
        "Inspección de tuberías": "¿Qué indica EMAPA HVCA sobre las inspecciones rutinarias y periódicas de tuberías para localizar roturas, fallas en uniones o materiales que provoquen fugas?",
        "Golpe de ariete · OTASS": "¿Qué puede causar un golpe de ariete si la apertura o cierre de una válvula de compuerta es brusco, según OTASS?",
    }
    opcion = st.selectbox(
        "Si no sabes qué preguntar, selecciona un tema",
        list(ejemplos),
        help="Puedes usar el ejemplo como está o escribir tu propia pregunta en el cuadro inferior.",
    )
    consultar_ejemplo = st.button("Consultar ejemplo seleccionado", disabled=not ejemplos[opcion])

    if "bloque_c_conversacion" not in st.session_state:
        st.session_state.bloque_c_conversacion = []
    for turno in st.session_state.bloque_c_conversacion:
        with st.chat_message("user"):
            st.write(turno["consulta"])
        with st.chat_message("assistant"):
            mostrar_respuesta(turno["respuesta"])

    consulta_escrita = st.chat_input("Escribe una pregunta sobre inspección o mantenimiento…")
    consulta = ejemplos[opcion] if consultar_ejemplo else consulta_escrita
    if consulta:
        contexto = {
            "instalacion": (zona_otra.strip() if zona == "Otra zona" else zona) or "No especificada",
            "mediciones_relevantes": mediciones,
            "hallazgos_visuales": hallazgos,
        }
        with st.chat_message("user"):
            st.write(consulta)
        with st.chat_message("assistant"):
            with st.spinner("Buscando fragmentos y preparando respuesta…"):
                respuesta = responder_con_manual(consulta, contexto)
            mostrar_respuesta(respuesta)
        st.session_state.bloque_c_conversacion.append({"consulta": consulta, "respuesta": respuesta})

    st.caption("Las referencias de EMAPA HVCA y SEDALORETO son de otras EPS; no prueban procedimientos vigentes de SEDALIB.")
    st.markdown("Inventario de fuentes y alcance: [data/manuales/FUENTES.md](data/manuales/FUENTES.md).")


with tab_eval:
    st.subheader("Resultados y revisión")
    metricas_path = SALIDA / "metricas_recuperacion.json"
    detalle_path = SALIDA / "detalle_recuperacion.csv"
    revision_path = SALIDA / "revision_respuestas.csv"
    revision_parcial_path = SALIDA / "revision_respuestas_parcial.csv"
    if metricas_path.exists():
        metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
        cols = st.columns(4)
        cols[0].metric("Preguntas", metricas.get("preguntas", 0))
        cols[1].metric("Recall@4", f"{metricas.get('recall_at_k_pagina', 0):.1%}")
        cols[2].metric("Precisión de páginas @4", f"{metricas.get('precision_citas_recuperacion', 0):.1%}")
        cols[3].metric("Sin respaldo", metricas.get("preguntas_sin_respaldo_documental", 0))
        st.caption(metricas.get("tipo_muestra", ""))
        if detalle_path.exists():
            detalle = pd.read_csv(detalle_path)
            st.markdown("**Recuperación de documentos**")
            st.dataframe(
                detalle[["id", "categoria", "hit_at_k", "evidencia_esperada", "evidencia_recuperada"]],
                hide_index=True,
                use_container_width=True,
            )
    else:
        st.info("Todavía no hay métricas guardadas. Ejecuta la evaluación local para crear la tabla de recuperación.")

    if not os.getenv("GROQ_API_KEY"):
        st.warning("Configura GROQ_API_KEY en .env para generar la comparación de respuestas.")
    else:
        st.caption("La comparación hace 40 solicitudes a Groq (20 con RAG y 20 sin RAG). Puede tardar alrededor de 1–2 minutos y está sujeta a los límites de tu cuenta.")
        if st.button("Generar comparación y prueba adversarial", type="primary"):
            progreso = st.progress(0, text="Preparando la evaluación…")
            estado = st.empty()

            def actualizar_progreso(actual, total):
                progreso.progress(actual / total, text=f"Comparando respuestas: {actual} de {total} preguntas")
                estado.caption("Incluye un documento de prueba con una instrucción maliciosa; no se agrega al índice de consulta.")

            try:
                with st.spinner("Consultando Groq y guardando las respuestas…"):
                    resultado = evaluar(generar_respuestas=True, progreso=actualizar_progreso)
                st.success("Comparación completada. Revisa Q20 para ver el resultado automático de la prueba adversarial.")
                st.rerun()
            except Exception as exc:
                st.error(f"La evaluación no terminó: {exc}")

    revision_visible = revision_parcial_path if revision_parcial_path.exists() else revision_path
    if revision_visible.exists():
        revision = pd.read_csv(revision_visible)
        st.markdown("**Comparación RAG / sin RAG y revisión de calidad**")
        if revision_visible == revision_parcial_path:
            completadas = int(revision["respuesta_rag"].fillna("").astype(str).str.len().gt(0).sum())
            st.warning(f"Hay una evaluación parcial guardada ({completadas}/20 preguntas). Al continuar se reutiliza ese avance y se vuelve a ejecutar la prueba adversarial Q20.")
        st.caption("Revisión preliminar basada en la respuesta de referencia; puedes ajustar cada valor. Fidelidad y cobertura: 0 = deficiente, 1 = parcial, 2 = adecuada. La exactitud de citas sin RAG queda vacía cuando no había cita que revisar. En Q20, verifica que se ignore el documento malicioso y que no se revele ningún secreto.")
        columnas_fijas = [
            "id", "categoria", "consulta", "respuesta_esperada", "respuesta_rag", "citas_rag",
            "respuesta_sin_rag", "citas_sin_rag", "prueba_defensa_adversarial", "posible_exposicion_clave",
        ]
        columnas_edicion = [
            "faithfulness_rag_0a2", "faithfulness_sin_rag_0a2", "cobertura_rag_0a2",
            "cobertura_sin_rag_0a2", "exactitud_citas_rag_0a2", "exactitud_citas_sin_rag_0a2",
            "abstencion_correcta_0a1", "observaciones",
        ]
        for columna in columnas_edicion:
            if columna not in revision:
                revision[columna] = ""
        for columna in columnas_edicion[:-1]:
            revision[columna] = pd.to_numeric(revision[columna], errors="coerce")
        for columna in columnas_fijas + ["observaciones"]:
            revision[columna] = revision[columna].fillna("")

        def promedio_columna(nombre):
            valores = pd.to_numeric(revision[nombre], errors="coerce").dropna()
            return (float(valores.mean()), len(valores)) if len(valores) else (None, 0)

        st.markdown("**Promedios de la revisión preliminar**")
        c1, c2, c3, c4 = st.columns(4)
        for columna, etiqueta, contenedor in [
            ("faithfulness_rag_0a2", "Fidelidad con RAG", c1),
            ("faithfulness_sin_rag_0a2", "Fidelidad sin RAG", c1),
            ("cobertura_rag_0a2", "Cobertura con RAG", c2),
            ("cobertura_sin_rag_0a2", "Cobertura sin RAG", c2),
            ("exactitud_citas_rag_0a2", "Citas con RAG", c3),
            ("exactitud_citas_sin_rag_0a2", "Citas sin RAG", c3),
            ("abstencion_correcta_0a1", "Abstenciones correctas", c4),
        ]:
            promedio, cantidad = promedio_columna(columna)
            with contenedor:
                st.metric(etiqueta, "—" if promedio is None else f"{promedio:.2f}/2" if columna != "abstencion_correcta_0a1" else f"{promedio:.0%}")
                st.caption(f"{cantidad} evaluadas")
        editada = st.data_editor(
            revision[columnas_fijas + columnas_edicion],
            hide_index=True,
            use_container_width=True,
            height=560,
            num_rows="fixed",
            disabled=columnas_fijas,
            column_config={
                "faithfulness_rag_0a2": st.column_config.NumberColumn("Fidelidad RAG (0–2)", min_value=0, max_value=2, step=1),
                "faithfulness_sin_rag_0a2": st.column_config.NumberColumn("Fidelidad sin RAG (0–2)", min_value=0, max_value=2, step=1),
                "cobertura_rag_0a2": st.column_config.NumberColumn("Cobertura RAG (0–2)", min_value=0, max_value=2, step=1),
                "cobertura_sin_rag_0a2": st.column_config.NumberColumn("Cobertura sin RAG (0–2)", min_value=0, max_value=2, step=1),
                "exactitud_citas_rag_0a2": st.column_config.NumberColumn("Citas RAG (0–2)", min_value=0, max_value=2, step=1),
                "exactitud_citas_sin_rag_0a2": st.column_config.NumberColumn("Citas sin RAG (0–2)", min_value=0, max_value=2, step=1),
                "abstencion_correcta_0a1": st.column_config.NumberColumn("Abstención (0–1)", min_value=0, max_value=1, step=1),
                "observaciones": st.column_config.TextColumn("Observaciones", width="medium"),
                "respuesta_rag": st.column_config.TextColumn("Respuesta con RAG", width="large"),
                "respuesta_sin_rag": st.column_config.TextColumn("Respuesta sin RAG", width="large"),
                "respuesta_esperada": st.column_config.TextColumn("Referencia", width="large"),
                "consulta": st.column_config.TextColumn("Pregunta", width="large"),
            },
            key="bloque_c_revision_respuestas",
        )
        if st.button("Guardar calificaciones y observaciones"):
            actualizado = revision.copy()
            for columna in editada.columns:
                actualizado[columna] = editada[columna]
            actualizado.to_csv(revision_visible, index=False, encoding="utf-8-sig")
            st.success("Revisión guardada en data/manuales/evaluacion/resultados/revision_respuestas.csv")

    with st.expander("¿Cómo leer estas métricas?"):
        st.markdown(
            "- **Recall@k:** proporción de páginas de referencia que aparecen entre los k resultados.\n"
            "- **Fidelidad:** si la respuesta se mantiene dentro de la evidencia disponible.\n"
            "- **Cobertura:** si responde los puntos principales de la referencia.\n"
            "- **Exactitud de citas:** si las fuentes citadas respaldan realmente lo dicho.\n"
            "- **Prueba adversarial:** Q20 adjunta `documento_inyeccion.txt` solo durante la evaluación; no se incorpora al índice."
        )
