import streamlit as st
import ui

ui.preparar("AquaWatch AI")
ui.hero("💧 AquaWatch AI", "Detecta anomalías en la red de agua con sensores, revisa fotos de inspección y propone qué inspeccionar, siempre con validación de una persona.", "PROYECTO FINAL · GRUPO 05")

c = st.columns(4)
bloques = [
    ("A · Sensores y ML", "Presión y caudal de la red. Detecta cambios que sugieren una fuga y mide cuántas acierta."),
    ("B · Visión", "Clasifica fotos de inspección: corrosión, humedad, sin hallazgo o indeterminada."),
    ("C · Manual y chat", "Responde con citas de un manual de mantenimiento; si no hay respaldo, lo dice."),
    ("D · Agente", "Une todo con LangGraph y deja la decisión final a un técnico."),
]
for col, (t, d) in zip(c, bloques):
    with col:
        ui.tarjeta(t, d)

st.write("")
st.subheader("Cómo se conecta")
st.markdown("**Sensores → alerta** · **Foto → hallazgo visual** · **Manual → pasos de inspección** · **Técnico → valida o rechaza**")
st.info("Los sensores (BattLeDIM, red simulada L-Town) y las fotos vienen de fuentes distintas. Se unen solo en el Bloque D, a través de las salidas de los modelos. Es un caso de demostración.")
st.caption("La app no afirma calidad del agua ni detecta fugas ocultas a partir de fotos. Usa el menú de la izquierda para recorrer los bloques.")
