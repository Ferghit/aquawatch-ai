import streamlit as st
import ui

ui.preparar("AquaWatch AI")
ui.hero("💧 AquaWatch AI", "Detecta anomalías en la red de agua con sensores, revisa fotos de inspección y propone qué inspeccionar, siempre con validación de una persona.", "PROYECTO FINAL · GRUPO 05")

# Estilos propios de esta página (no tocan ui.py, que comparten todos los bloques)
CSS_INICIO = """
<style>
.aw-sec { display:flex; align-items:center; gap:.7rem; margin:1.7rem 0 .9rem; }
.aw-sec .n { background:@AZUL@; color:#fff; border-radius:999px; font-size:.75rem; font-weight:700; padding:.15rem .65rem; }
.aw-sec h3 { margin:0; padding:0; font-size:1.3rem; color:#0F172A; }
.aw-sec .l { flex:1; height:1px; background:#E2E8F0; }
.aw-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:1rem; }
.aw-ic { --c:@AZUL@; background:#fff; border:1px solid #E2E8F0; border-top:4px solid var(--c); border-radius:14px;
  padding:1rem 1.1rem 1.15rem; box-shadow:0 1px 2px rgba(15,23,42,.04); }
.aw-ic .t { display:flex; align-items:center; gap:.55rem; font-weight:700; color:@AZUL_OSC@; margin-bottom:.45rem; font-size:1rem; }
.aw-ic .e { background:color-mix(in srgb, var(--c) 14%, white); border-radius:10px; width:2rem; height:2rem;
  display:flex; align-items:center; justify-content:center; font-size:1.05rem; }
.aw-ic p { margin:0; color:#334155; font-size:.92rem; line-height:1.55; }
.aw-bl { background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:1rem 1.1rem; display:flex; gap:.9rem;
  align-items:flex-start; box-shadow:0 1px 2px rgba(15,23,42,.04); }
.aw-bl .b { flex:none; width:2.7rem; height:2.7rem; border-radius:12px; background:linear-gradient(135deg,@AZUL_OSC@,@AZUL@);
  color:#fff; font-weight:800; font-size:1.25rem; display:flex; align-items:center; justify-content:center; }
.aw-bl h4 { margin:0 0 .25rem; padding:0; font-size:1rem; color:@AZUL_OSC@; }
.aw-bl p { margin:0; color:#334155; font-size:.92rem; line-height:1.5; }
.aw-bl .tag { display:inline-block; margin-top:.55rem; background:#F0F9FF; border:1px solid #BAE6FD; color:@AZUL_OSC@;
  border-radius:999px; padding:.05rem .65rem; font-size:.75rem; font-weight:600; }
.aw-flow { display:flex; flex-wrap:wrap; align-items:stretch; gap:.6rem; }
.aw-st { flex:1 1 190px; background:#F0F9FF; border:1px solid #BAE6FD; border-radius:14px; padding:.85rem 1rem; }
.aw-st .k { font-size:.75rem; color:@GRIS@; text-transform:uppercase; letter-spacing:.04em; }
.aw-st .v { font-weight:700; color:@AZUL_OSC@; font-size:1.05rem; margin-top:.1rem; }
.aw-arr { align-self:center; color:@AZUL@; font-size:1.5rem; font-weight:700; }
.aw-note { border-left:4px solid @AMBAR@; background:#FFFBEB; border-radius:8px; padding:.75rem 1rem; color:#78350F;
  font-size:.92rem; margin-top:1.1rem; line-height:1.5; }
.aw-ic ul { margin:.45rem 0 0; padding-left:1.1rem; color:#334155; font-size:.9rem; line-height:1.55; }
.aw-ic li { margin-bottom:.25rem; }
.aw-ic .src { color:#64748B; font-size:.8rem; margin-top:.6rem; }
@media (max-width: 900px) { .aw-arr { display:none; } }
</style>
"""
for token, valor in (("@AZUL_OSC@", ui.AZUL_OSC), ("@AZUL@", ui.AZUL), ("@GRIS@", ui.GRIS), ("@AMBAR@", ui.AMBAR)):
    CSS_INICIO = CSS_INICIO.replace(token, valor)
st.markdown(CSS_INICIO, unsafe_allow_html=True)


def seccion(numero, titulo):
    st.markdown(f'<div class="aw-sec"><span class="n">{numero}</span><h3>{titulo}</h3><span class="l"></span></div>', unsafe_allow_html=True)


# 1. El proyecto
seccion("01", "Tema, problema y objetivo")
resumen = [
    ("🎯", ui.AZUL, "Tema", "AquaWatch AI es un sistema de apoyo a la inspección de redes de agua. Combina sensores, fotos de inspección, un manual con chat y un agente, y deja la decisión final a una persona."),
    ("⚠️", ui.AMBAR, "Problema", "Las fugas empiezan sin aviso y pueden pasar semanas sin detectarse. Mirando solo los sensores es difícil distinguirlas del consumo normal, que cambia cada día."),
    ("✅", ui.VERDE, "Objetivo", "Detectar a tiempo, con sensores de presión y caudal, cuándo empieza una posible fuga, y apoyar la decisión de qué inspeccionar."),
    ("🧠", "#7C3AED", "Tipo de aprendizaje (Bloque A)", "Detección de anomalías tratada como clasificación binaria (anomalía sí o no); no es regresión. Se comparan un Baseline estadístico, IsolationForest (no supervisado) y RandomForest (supervisado)."),
]
html = "".join(
    f'<div class="aw-ic" style="--c:{color}"><div class="t"><span class="e">{icono}</span>{titulo}</div><p>{texto}</p></div>'
    for icono, color, titulo, texto in resumen
)
st.markdown(f'<div class="aw-grid">{html}</div>', unsafe_allow_html=True)

# 2. Los bloques
seccion("02", "Los cuatro bloques")
bloques = [
    ("A", "Sensores y ML", "Presión y caudal de la red. Detecta cambios que sugieren una fuga y mide cuántas acierta.", "Series de tiempo"),
    ("B", "Visión", "Clasifica fotos de inspección: corrosión, humedad, sin hallazgo o indeterminada.", "Imágenes"),
    ("C", "Manual y chat", "Responde con citas de un manual de mantenimiento; si no hay respaldo, lo dice.", "Texto y citas"),
    ("D", "Agente", "Une todo con LangGraph y deja la decisión final a un técnico.", "Decisión con validación humana"),
]
html = "".join(
    f'<div class="aw-bl"><div class="b">{letra}</div><div><h4>{titulo}</h4><p>{texto}</p><span class="tag">{etiqueta}</span></div></div>'
    for letra, titulo, texto, etiqueta in bloques
)
st.markdown(f'<div class="aw-grid">{html}</div>', unsafe_allow_html=True)

# 3. Cómo se conecta
seccion("03", "Cómo se conecta")
pasos = [("Sensores", "Alerta"), ("Foto", "Hallazgo visual"), ("Manual", "Pasos de inspección"), ("Técnico", "Valida o rechaza")]
partes = []
for i, (origen, resultado) in enumerate(pasos):
    partes.append(f'<div class="aw-st"><div class="k">{origen}</div><div class="v">{resultado}</div></div>')
    if i < len(pasos) - 1:
        partes.append('<div class="aw-arr">→</div>')
st.markdown(f'<div class="aw-flow">{"".join(partes)}</div>', unsafe_allow_html=True)
st.markdown('<div class="aw-note"><b>Caso de demostración.</b> Los sensores (BattLeDIM, red simulada L-Town) y las fotos vienen de fuentes distintas. Se unen solo en el Bloque D, a través de las salidas de los modelos.</div>', unsafe_allow_html=True)

# 4. De dónde salen los datos
seccion("04", "De dónde salen los datos")
datos = f"""
<div class="aw-grid" style="grid-template-columns:repeat(auto-fit,minmax(340px,1fr))">
<div class="aw-ic" style="--c:{ui.AZUL}"><div class="t"><span class="e">📈</span>Dataset 1 · Sensores</div>
<p><b>BattLeDIM</b> (Battle of the Leakage Detection and Isolation Methods), una red de distribución de agua <b>simulada</b> llamada L-Town.</p>
<ul>
<li>Usamos presión (33 sensores) y caudal (3 sensores), medidos cada 5 minutos y resumidos por hora.</li>
<li>Las fugas reales del dataset sirven solo para calificar al detector.</li>
<li><b>2018</b>: entrenar y validar (14 fugas). <b>2019</b>: prueba final (19 fugas).</li>
</ul>
<div class="src">Fuente: sitio de la competencia BattLeDIM, battledim.ucy.ac.cy</div></div>
<div class="aw-ic" style="--c:{ui.AMBAR}"><div class="t"><span class="e">📷</span>Dataset 2 · Fotos de inspección</div>
<p><b>407 fotos</b> en 4 clases, de origen público (la guía menciona <b>Roboflow Universe</b>). Proyecto, autor y licencia originales aún sin verificar.</p>
<ul>
<li><b>Corrosión (120):</b> dataset «corrosion classification», corrosión de metal en general.</li>
<li><b>Humedad (120):</b> dataset «Mouldy wall classification», moho en paredes.</li>
<li><b>Sin hallazgo (107):</b> dataset «Non Corroded Pipe», tuberías sin corrosión.</li>
<li><b>Indeterminada (60):</b> copias degradadas artificialmente (sintéticas).</li>
</ul>
<div class="src">Prueba externa: fotos propias del equipo. Cada foto conserva la licencia de su dataset de origen.</div></div>
</div>
"""
st.markdown(datos, unsafe_allow_html=True)
st.markdown('<div class="aw-note"><b>Limitación declarada.</b> Los sensores y las fotos no son de la misma instalación, y las fotos no son todas de tuberías de agua. Por eso evaluamos que el flujo funcione, no la exactitud sobre una red real. Los datos sintéticos se declaran como tales.</div>', unsafe_allow_html=True)

st.write("")
st.caption("La app no afirma calidad del agua ni detecta fugas ocultas a partir de fotos. Usa el menú de la izquierda para recorrer los bloques.")
