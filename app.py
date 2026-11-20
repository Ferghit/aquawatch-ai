"""Entrada de AquaWatch AI:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="AquaWatch AI", page_icon="💧", layout="wide")
paginas = [
    st.Page("Inicio.py", title="Inicio", icon="💧", default=True),
    st.Page("pages/1_Bloque_A_Sensores_y_ML.py", title="Bloque A · Sensores y ML", icon="📈"),
    st.Page("pages/2_Bloque_B_Vision.py", title="Bloque B · Visión", icon="📷"),
    st.Page("pages/3_Bloque_C_Manual_y_Chat.py", title="Bloque C · Manual y chat", icon="📚"),
    st.Page("pages/4_Bloque_D_Agente.py", title="Bloque D · Agente", icon="🤖"),
]
st.navigation(paginas).run()
