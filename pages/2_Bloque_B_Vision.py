import json, sys
from pathlib import Path
import pandas as pd, streamlit as st
import plotly.graph_objects as go

AQUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI))
import ui
from src.vision import config as C

ui.preparar("Bloque B - Visión")
ui.hero("Bloque B: Visión", "¿Qué se ve en la foto de inspección? Corrosión, humedad, sin hallazgo, o una imagen que no se puede evaluar.", "PERSONA 2 · FOTOS DE INSPECCIÓN")

R = C.RES
if not (R / "metricas_efficientnet.json").exists() or not C.WEIGHTS_PATH.exists():
    st.error("Faltan los resultados del Bloque B. Ejecuta en la terminal, dentro de la carpeta del proyecto:  "
             "python -m src.vision.prepare_data && python -m src.vision.baseline && python -m src.vision.train_cnn && python -m src.vision.evaluate")
    st.stop()

M = json.load(open(R / "metricas_efficientnet.json", encoding="utf-8"))
T = M["test"]["con_umbral"]
ETQ = C.CLASS_LABELS
pct = lambda x: f"{x:.0%}"

k = st.columns(4)
with k[0]: ui.kpi("Macro-F1 (prueba)", f'{T["macro_f1"]:.2f}', f'IC 95 %: {M["test"]["macro_f1_IC95"][0]:.2f}–{M["test"]["macro_f1_IC95"][1]:.2f} · {T["n"]} fotos')
with k[1]: ui.kpi("Recall de hallazgos", pct(T["recall_hallazgos_deteccion"]), "corrosión o humedad reales marcadas como hallazgo")
with k[2]: ui.kpi("Indeterminadas detectadas", pct(M["test"]["indeterminadas_detectadas_%"]), "fotos malas que el sistema no evalúa")
with k[3]: ui.kpi("Umbral de confianza", f'{M["umbral"]:.2f}', "bajo este valor la foto es «no evaluable»")
st.write("")

t1, t2, t3, t4, t5 = st.tabs(["📷 Probar una foto", "🗂️ Datos", "📊 Modelos y métricas", "🔍 Aciertos y errores", "⚠️ Límites"])

# ------------------------------------------------------------------ probar una foto
with t1:
    from src.vision.inspeccion import analizar_inspeccion_visual
    st.write("Sube una foto de una tubería, llave, unión o pared. El sistema responde con la clase, la confianza y si la foto es evaluable.")
    up = st.file_uploader("Foto (JPG o PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        r = analizar_inspeccion_visual(up.getvalue())
        c1, c2 = st.columns([1, 1])
        if not r["error"]:
            with c1:
                st.image(up, use_container_width=True)
        with c2:
            if r["error"]:
                st.error(r["error"])
            elif r["evaluable"]:
                st.markdown('<span class="aw-pill aw-ok">EVALUABLE</span>', unsafe_allow_html=True)
                st.subheader(r["etiqueta"])
                st.metric("Confianza", f'{r["confianza"]:.0%}')
            else:
                st.markdown('<span class="aw-pill aw-wait">NO EVALUABLE</span>', unsafe_allow_html=True)
                st.subheader("No se puede evaluar esta foto")
                motivo = "El modelo la reconoce como borrosa, oscura, pixelada o tapada." if r["motivo"] == "imagen indeterminada" \
                    else f'La confianza ({r["confianza"]:.0%}) está bajo el umbral ({r["umbral"]:.0%}). Lo más probable era «{ETQ[r["clase_modelo"]]}», pero no alcanza para afirmarlo.'
                st.write(motivo + " Toma otra foto con buena luz, enfocada y sin objetos encima.")
            if r["probabilidades"]:
                pr = r["probabilidades"]
                fig = go.Figure(go.Bar(x=[pr[c] for c in C.CLASSES], y=[ETQ[c] for c in C.CLASSES], orientation="h",
                                       marker_color=[ui.AZUL if c == r["clase_modelo"] else "#94A3B8" for c in C.CLASSES],
                                       text=[f"{pr[c]:.0%}" for c in C.CLASSES], textposition="outside"))
                fig.update_layout(height=230, margin=dict(l=0, r=30, t=10, b=0), xaxis=dict(range=[0, 1.1], tickformat=".0%"), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)
        with st.expander("Salida de analizar_inspeccion_visual (lo que recibe el agente)"):
            st.json(r)
    st.caption("Es un clasificador de fotos: no mide el grado de daño, no detecta fugas ocultas ni dice nada sobre la calidad del agua.")

# ------------------------------------------------------------------ datos
with t2:
    if C.MANIFEST.exists():
        df = pd.read_csv(C.MANIFEST)
        a, b = st.columns(2)
        with a:
            st.markdown("**Fotos por clase y conjunto**")
            ct = pd.crosstab(df.clase.map(ETQ), df.split)[["train", "val", "test"]]
            ct["total"] = ct.sum(axis=1); st.dataframe(ct, use_container_width=True)
            st.caption(f"{len(df)} fotos en {df.grupo.nunique()} grupos de similitud. La revisión posterior encontró versiones degradadas de una misma escena en conjuntos distintos.")
        with b:
            st.markdown("**Tamaño original de las fotos**")
            sz = df.assign(tamaño=df.ancho_original.astype(str) + "×" + df.alto_original.astype(str)).groupby(["clase", "tamaño"]).size().rename("fotos").reset_index()
            st.dataframe(sz, use_container_width=True, hide_index=True)
            st.caption("Cada clase venía con un tamaño distinto; el modelo podía aprender el tamaño en vez del contenido. Todas se redimensionaron a 224×224.")
        st.markdown("**Clase indeterminada:** 60 fotos degradadas a propósito (desenfoque, oscuridad, pixelado, banda que tapa la imagen). En el entrenamiento se generan además degradaciones nuevas, solo a partir de fotos de entrenamiento.")
        st.info("Inventario y revisión visual en `src/vision/DATASETS.md`. Los proyectos de origen y sus licencias siguen sin verificarse.")
    else:
        st.warning("Falta manifest.csv. Ejecuta python -m src.vision.prepare_data")

# ------------------------------------------------------------------ modelos
with t3:
    comp = pd.read_csv(R / "comparacion_test.csv")
    comp.columns = ["Modelo", "Exactitud", "Macro-F1", "Recall hallazgos (detección)", "Recall hallazgos (clase exacta)"]
    st.markdown("**Prueba interna** (el umbral se eligió con validación)")
    st.caption("Las métricas son históricas. Se ajustó el entrenamiento después de revisar errores de prueba y se encontraron variantes de una misma escena en distintos conjuntos.")
    st.dataframe(comp.style.format({c: "{:.2f}" for c in comp.columns[1:]}), use_container_width=True, hide_index=True)
    pc = pd.DataFrame(T["por_clase"]).T.rename(index=ETQ)[["precision", "recall", "f1-score", "support"]]
    pc.columns = ["Precisión", "Recall", "F1", "Fotos"]
    st.markdown("**Por clase (EfficientNet-B0 + umbral)**")
    st.dataframe(pc.style.format({"Precisión": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}", "Fotos": "{:.0f}"}), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1: st.image(str(R / "cm_efficientnet_test.png"), caption="Matriz de confusión · EfficientNet-B0 · prueba")
    with c2: st.image(str(R / "cm_baseline_test.png"), caption="Matriz de confusión · referencia simple · prueba")
    d1, d2 = st.columns(2)
    with d1: st.image(str(R / "curvas_entrenamiento.png"), caption="Entrenamiento")
    with d2: st.image(str(R / "curva_umbral.png"), caption="Elección del umbral en validación")
    st.markdown("**Prueba externa con fotos propias**")
    if "test_externo" in M:
        E = M["test_externo"]
        matriz_externa = E["matriz_confusion"]
        aciertos = sum(fila[i] for i, fila in enumerate(matriz_externa))
        exactitud = f'{100 * E["accuracy"]:.1f}'.replace(".", ",")
        macro_f1 = f'{E["macro_f1"]:.3f}'.replace(".", ",")
        recall = f'{100 * E["recall_hallazgos_deteccion"]:.1f}'.replace(".", ",")
        st.write(f'Exactitud del {exactitud} % ({aciertos}/{E["n"]}) · macro-F1 {macro_f1} · recall de hallazgos del {recall} %')
        aciertos_por_clase = [
            f"{ETQ[clase]} {fila[i]}/{sum(fila)}"
            for i, (clase, fila) in enumerate(zip(C.CLASSES, matriz_externa))
        ]
        st.caption("Aciertos por clase · " + " · ".join(aciertos_por_clase))
        st.caption(
            "La primera validación fue preliminar, con tres fotos por clase. "
            "El único error de esa prueba fue corrosion_1.jpeg, clasificada como sin hallazgo con 52,8 % de confianza."
        )
        st.image(str(R / "cm_externo.png"))
    else:
        st.info("Este informe aún no contiene métricas externas. Consulta el resultado de la primera prueba en `src/vision/DATASETS.md`.")

# ------------------------------------------------------------------ ejemplos
with t4:
    expl = json.load(open(R / "explicaciones.json", encoding="utf-8")) if (R / "explicaciones.json").exists() else {}
    for archivo, titulo in (("ejemplos_aciertos.png", "Bien clasificadas"), ("ejemplos_errores.png", "Errores en la prueba"), ("ejemplos_dificiles.png", "Casos difíciles (acierto con poco margen)")):
        if (R / archivo).exists():
            st.markdown(f"**{titulo}**"); st.image(str(R / archivo), use_container_width=True)
            if expl.get(archivo):
                st.write(expl[archivo])
    pt = pd.read_csv(R / "predicciones_test.csv")
    with st.expander("Todas las predicciones de la prueba"):
        st.dataframe(pt, use_container_width=True, hide_index=True)
    if (R / "revisar_etiquetas.csv").exists():
        n = max(len(pd.read_csv(R / "revisar_etiquetas.csv")), 0)
        st.caption(f"Fotos con posible etiqueta errónea (el modelo contradice la etiqueta con >85 % de seguridad): {n}. Lista en revisar_etiquetas.csv.")

# ------------------------------------------------------------------ límites
with t5:
    st.markdown(f"""
- **Pocas fotos de prueba.** {T["n"]} fotos, de las cuales solo {T["por_clase"]["indeterminada"]["support"]:.0f} son indeterminadas: un par de aciertos o fallos mueve mucho las métricas (ver el intervalo de confianza arriba).
- **La clase indeterminada es la más frágil.** Son fotos degradadas a propósito y hay pocas; el modelo la aprendió peor que las otras clases (ver explicación en el README).
- **El material de entrenamiento mezcla tuberías, otras estructuras y paredes.** La primera prueba externa aporta evidencia preliminar con fotos propias.
- **No mide gravedad** ni detecta fugas ocultas, ni evalúa la calidad del agua. Solo dice qué se ve en la foto.
- **Humedad ≠ fuga.** Una mancha en la pared puede venir de otras causas; el sistema solo la marca como «humedad aparente».
- Decisión final siempre del técnico (Bloque D).
""")
