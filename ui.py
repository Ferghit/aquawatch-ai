"""Estilos y componentes compartidos de AquaWatch AI."""
import streamlit as st

AZUL, AZUL_OSC, VERDE, AMBAR, ROJO, GRIS = "#0E7490", "#0B4F6C", "#16A34A", "#D97706", "#DC2626", "#64748B"

CSS = f"""
<style>
.block-container, [data-testid="stMainBlockContainer"], .stMainBlockContainer, section.main > div {{ padding: 1.6rem 2.5rem 2rem 2.5rem !important; max-width: 100% !important; width: 100% !important; }}
.aw-hero {{ background: linear-gradient(120deg, {AZUL_OSC} 0%, {AZUL} 60%, #38BDF8 100%); color: #fff;
  padding: 1.6rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem; }}
.aw-hero h1 {{ margin: 0; font-size: 2rem; color: #fff; padding: 0; }}
.aw-hero p {{ margin: .35rem 0 0; opacity: .92; font-size: 1.02rem; }}
.aw-tag {{ display:inline-block; background: rgba(255,255,255,.18); border-radius: 999px; padding: .15rem .7rem; font-size: .78rem; margin-bottom: .5rem; }}
.aw-card {{ background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding: 1rem 1.1rem; min-height: 150px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
.aw-card h4 {{ margin:0 0 .3rem; font-size:1rem; color:{AZUL_OSC}; }}
.aw-card p {{ margin:0; color:#334155; font-size:.92rem; }}
.aw-kpi {{ background:#F0F9FF; border:1px solid #BAE6FD; border-radius:14px; padding:.8rem 1rem; }}
.aw-kpi .v {{ font-size:1.9rem; font-weight:700; color:{AZUL_OSC}; line-height:1.1; }}
.aw-kpi .l {{ font-size:.82rem; color:{GRIS}; text-transform:uppercase; letter-spacing:.04em; }}
.aw-kpi .h {{ font-size:.8rem; color:#475569; margin-top:.15rem; }}
.aw-pill {{ display:inline-block; border-radius:999px; padding:.1rem .65rem; font-size:.78rem; font-weight:600; }}
.aw-ok {{ background:#DCFCE7; color:#166534; }} .aw-no {{ background:#FEE2E2; color:#991B1B; }} .aw-wait {{ background:#FEF3C7; color:#92400E; }}
[data-testid="stSidebar"] {{ background:#F0F9FF; }}
</style>
"""


def preparar(titulo_pagina, icono="💧"):
    try:                       # con st.navigation, app.py ya configura la pagina
        st.set_page_config(page_title=titulo_pagina, page_icon=icono, layout="wide")
    except Exception:
        pass
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 💧 AquaWatch AI")
        st.caption("Grupo 05 · Sistemas Inteligentes\nUNT · 2026-II")
        st.divider()
        st.caption("Demo: sensores (BattLeDIM, red simulada) y fotos de fuentes distintas. Se combinan solo en el Bloque D.")


def hero(titulo, subtitulo, etiqueta=""):
    tag = f'<div class="aw-tag">{etiqueta}</div>' if etiqueta else ""
    st.markdown(f'<div class="aw-hero">{tag}<h1>{titulo}</h1><p>{subtitulo}</p></div>', unsafe_allow_html=True)


def tarjeta(titulo, texto):
    st.markdown(f'<div class="aw-card"><h4>{titulo}</h4><p>{texto}</p></div>', unsafe_allow_html=True)


def kpi(etiqueta, valor, ayuda=""):
    st.markdown(f'<div class="aw-kpi"><div class="l">{etiqueta}</div><div class="v">{valor}</div><div class="h">{ayuda}</div></div>', unsafe_allow_html=True)


def pendiente(bloque, titulo, responsable, entrega, recibe):
    hero(f"{bloque}: {titulo}", "Esta página la completa el responsable del bloque.", "EN CONSTRUCCIÓN")
    c1, c2 = st.columns(2)
    with c1:
        tarjeta("Qué entrega este bloque", entrega)
    with c2:
        tarjeta("Qué recibe del bloque anterior", recibe)
    st.markdown(f'<br><span class="aw-pill aw-wait">Responsable: {responsable}</span>', unsafe_allow_html=True)
