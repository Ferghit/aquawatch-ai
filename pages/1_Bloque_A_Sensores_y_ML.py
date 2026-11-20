import json, sys
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

AQUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI))
import ui
from src.ml import sensores as S

ui.preparar("Bloque A - Sensores y ML")
RES = S.RESULTADOS
ui.hero("Bloque A: Sensores y ML", "¿Cambió la presión de la red como cuando empieza una fuga? Tres modelos, evaluados contra las fugas reales de una red simulada.", "PERSONA 1 · BATTLEDIM (RED SIMULADA L-TOWN)")

if not (RES / "metricas.json").exists():
    st.error("Faltan resultados. Ejecuta en la terminal, dentro de la carpeta aquawatch:  python -m src.ml.entrenar")
    st.stop()
m = json.load(open(RES / "metricas.json")); notas = m["notas"]; mejor = m["mejor_modelo"]
NOMBRES = {"baseline": "Baseline (umbral por franja)", "isolation_forest": "IsolationForest", "random_forest": "RandomForest"}
COLORES = {"baseline": ui.AZUL, "isolation_forest": ui.AMBAR, "random_forest": ui.GRIS}
prueba = lambda k: m[k]["prueba_2019"]


@st.cache_data(show_spinner="Cargando datos...")
def datos(anio):
    p, f, fu = S.cargar_anio(anio)
    return p, f, fu, S.tabla_eventos(fu)


@st.cache_data(show_spinner="Cargando datos...")
def resumen_crudo(anio):
    d = S.ubicar_datos()
    P = pd.read_csv(d / f"{anio}_SCADA_Pressures.csv", sep=";", decimal=",", usecols=lambda c: True)
    F = pd.read_csv(d / f"{anio}_SCADA_Flows.csv", sep=";", decimal=",")
    return {"filas": len(P), "sens_p": P.shape[1] - 1, "sens_q": F.shape[1] - 1, "falt_p": int(P.drop(columns="Timestamp").isna().sum().sum()), "falt_q": int(F.drop(columns="Timestamp").isna().sum().sum()),
            "desde": P["Timestamp"].iloc[0], "hasta": P["Timestamp"].iloc[-1]}


@st.cache_data(show_spinner="Cargando datos...")
def historial():
    p18, f18, _, _ = datos(2018); p19, f19, _, _ = datos(2019)
    return pd.concat([pd.concat([p18, f18], axis=1), pd.concat([p19, f19], axis=1)])


b = prueba(mejor)
k = st.columns(4)
with k[0]: ui.kpi("Mejor modelo", NOMBRES[mejor].split(" (")[0], "elegido por F1 en validación 2018")
with k[1]: ui.kpi("Detectadas en 2019", f'{b["detectados"]}/{b["eventos"]}', f'recall {b["recall"]:.0%}')
with k[2]: ui.kpi("Falsas alarmas 2019", b["falsas_alarmas"], f'{b["falsas_alarmas_por_mes"]:.1f} por mes')
with k[3]: ui.kpi("Latencia mediana", f'{b["latencia_mediana_h"]:.0f} h' if b["latencia_mediana_h"] is not None else "-", "desde que empieza la fuga")
st.write("")

t1, t2, t3, t4, t5, t6, t7 = st.tabs(["📖 Cómo funciona", "🔎 EDA", "📊 Modelos", "📈 Serie 2019", "🧾 Formulario de sensores", "🤖 Contrato del agente", "⚠️ Límites"])

with t1:
    c1, c2, c3 = st.columns(3)
    with c1: ui.tarjeta("1. Qué se mide", "Una fuga baja la presión y sube el caudal. Cada valor se compara con la mediana de esa misma hora del día en los 14 días previos (franja horaria).")
    with c2: ui.tarjeta("2. Qué es un acierto", f"Un evento es una fuga que empieza en el año. Se detecta si hay alarma en las {notas['ventana_deteccion_h']} h siguientes a su inicio.")
    with c3: ui.tarjeta("3. Qué es una falsa alarma", "Un episodio de alarma lejos de cualquier fuga. Los umbrales se fijaron solo con 2018.")
    st.write("")
    st.markdown(f"**Datos.** 33 sensores de presión y 3 de caudal cada 5 min, resumidos por hora. **Entrenamiento y validación: 2018** ({notas['eventos_2018']} fugas, validación por bloques de fechas con {notas['purga_dias']} días de purga). "
                f"**Prueba final: 2019** ({notas['eventos_2019']} fugas), sin usarla para ajustar nada. En el `Pipeline`, imputar y escalar se aprenden solo con el entrenamiento.")

with t2:
    anio = st.radio("Año", [2018, 2019], horizontal=True)
    p, f, fu, ev = datos(anio); rs = resumen_crudo(anio)
    c = st.columns(4)
    with c[0]: ui.kpi("Filas (5 min)", f'{rs["filas"]:,}'.replace(",", " "), f'{rs["desde"][:10]} a {rs["hasta"][:10]}')
    with c[1]: ui.kpi("Sensores", f'{rs["sens_p"]} + {rs["sens_q"]}', "presión + caudal")
    with c[2]: ui.kpi("Valores faltantes", rs["falt_p"] + rs["falt_q"], f'presión {rs["falt_p"]} · caudal {rs["falt_q"]}')
    with c[3]: ui.kpi("Fugas que empiezan", len(ev), "en el año")
    st.write("")
    st.markdown("**Tabla de trabajo** (hora, presión media de sensores elegidos, caudal, marca de fuga)")
    sel = st.multiselect("Sensores de presión", list(p.columns), default=S.PRESIONES_EJEMPLO)
    cq = st.selectbox("Caudal", S.CAUDALES, index=2)
    tabla = S.tabla_modelo(anio, sel or S.PRESIONES_EJEMPLO, cq)
    st.dataframe(tabla.head(300), use_container_width=True, height=240)
    st.caption(f"{len(tabla):,} filas por hora. `fuga_activa` = 1 si alguna tubería pierde agua en esa hora.".replace(",", " "))
    fig = go.Figure()
    for s_ in (sel or S.PRESIONES_EJEMPLO):
        fig.add_scatter(x=p.index, y=p[s_], mode="lines", name=s_, line=dict(width=1))
    for _, e in ev.iterrows():
        fig.add_vrect(x0=e.inicio, x1=e.fin, fillcolor="red", opacity=0.06, line_width=0)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="presión (m)", plot_bgcolor="white", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True); st.caption("Zonas rojas: fugas que empiezan y terminan dentro del año.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Dónde y cuándo ocurren las fugas** (cada tubería es una fuga)")
        st.dataframe(ev.rename(columns={"tuberia": "Tubería", "inicio": "Inicio", "fin": "Fin", "caudal_max_m3h": "Caudal máx. (m³/h)"}).round(1), hide_index=True, use_container_width=True)
    with c2:
        fb = go.Figure(go.Bar(x=ev["tuberia"], y=ev["caudal_max_m3h"], marker_color=ui.AZUL))
        fb.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="caudal máx. (m³/h)", plot_bgcolor="white"); st.plotly_chart(fb, use_container_width=True)
    st.caption("La ubicación es el identificador de la tubería: el subconjunto de datos no incluye el mapa de la red (L-TOWN.inp).")

with t3:
    filas = []
    for key, n in NOMBRES.items():
        val = m[key]["validacion_2018"]; t = prueba(key)
        filas.append({"Modelo": n, "F1 validación 2018": val["f1"], "Recall 2019": t["recall"], "Precisión 2019": t["precision"], "F1 prueba 2019": t["f1"],
                      "Detectadas 2019": f"{t['detectados']}/{t['eventos']}", "Falsas alarmas 2019": t["falsas_alarmas"], "Latencia mediana (h)": t["latencia_mediana_h"]})
    df = pd.DataFrame(filas)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for met, color in [("F1 validación 2018", "#94A3B8"), ("F1 prueba 2019", ui.AZUL)]:
            fig.add_bar(x=df["Modelo"], y=df[met], name=met, marker_color=color, text=df[met].round(2), textposition="outside")
        fig.update_layout(title="F1 por evento", height=330, barmode="group", margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(range=[0, 1]), legend=dict(orientation="h", y=-0.2), plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fe = go.Figure()
        fe.add_bar(x=list(NOMBRES.values()), y=[prueba(k_)["detectados"] for k_ in NOMBRES], name="Fugas detectadas", marker_color=ui.VERDE)
        fe.add_bar(x=list(NOMBRES.values()), y=[prueba(k_)["perdidos"] for k_ in NOMBRES], name="Fugas perdidas", marker_color=ui.ROJO)
        fe.add_bar(x=list(NOMBRES.values()), y=[prueba(k_)["falsas_alarmas"] for k_ in NOMBRES], name="Falsas alarmas", marker_color=ui.AMBAR)
        fe.update_layout(title="Errores y aciertos en prueba 2019", height=330, barmode="group", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="white")
        st.plotly_chart(fe, use_container_width=True)
    st.dataframe(df, hide_index=True, use_container_width=True, column_config={
        "F1 validación 2018": st.column_config.NumberColumn(format="%.2f"), "Recall 2019": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        "Precisión 2019": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1), "F1 prueba 2019": st.column_config.NumberColumn(format="%.2f")})
    st.info(f"El mejor modelo se eligió **solo con la validación de 2018**: {NOMBRES[mejor]}. En 2019 otro modelo puede quedar algo mejor, pero no se usa 2019 para decidir (sería hacer trampa). "
            f"Umbrales fijados con un máximo de {notas['presupuesto_falsas_alarmas_por_anio']} falsas alarmas por año.")
    st.warning("Ningún modelo detecta la mayoría de las fugas: con solo 14 fugas de entrenamiento y fugas pequeñas que casi no mueven la presión, el problema es difícil.")

with t4:
    sc = pd.read_csv(RES / "scores_2019.csv", index_col=0, parse_dates=True); ev = pd.read_csv(RES / "eventos_2019.csv", parse_dates=["inicio", "fin"])
    modelo = st.radio("Modelo", list(NOMBRES), format_func=NOMBRES.get, horizontal=True, index=list(NOMBRES).index(mejor))
    serie = sc[modelo]; umbral = m[modelo]["umbral"]
    fig = go.Figure(go.Scatter(x=serie.index, y=serie, mode="lines", name="puntuación", line=dict(width=1, color=COLORES[modelo])))
    fig.add_hline(y=umbral, line_dash="dash", line_color=ui.ROJO, annotation_text="umbral")
    for _, e in ev.iterrows():
        fig.add_vline(x=e.inicio, line_color="#0F172A", opacity=0.25)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="puntuación", plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True); st.caption("Líneas oscuras: inicio real de cada fuga de 2019.")
    alarma = serie > umbral; filas = []
    for _, e in ev.iterrows():
        w = alarma[e.inicio:e.inicio + pd.Timedelta(hours=S.VENTANA_H)]; det = bool(w.any())
        filas.append({"Tubería": e.tuberia, "Inicio": e.inicio, "Caudal máx. (m³/h)": round(e.caudal_max_m3h, 1), "Detectada": "✅ sí" if det else "❌ no",
                      "Latencia (h)": round((w.idxmax() - e.inicio).total_seconds() / 3600) if det else None})
    st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
    st.caption("Las fugas pequeñas (menos de unos 10 m³/h) casi no mueven la presión: ahí está la mayoría de los fallos.")

with t5:
    st.markdown("Ingresa una lectura de sensores y evalúala. Se validan **tipo de dato, unidades, rango físico y valores faltantes**.")
    H = historial()
    ev19 = pd.read_csv(RES / "eventos_2019.csv", parse_dates=["inicio"])
    fecha = st.slider("Momento de la lectura (se cargan los valores reales de esa hora)", min_value=pd.Timestamp("2019-02-01").to_pydatetime(), max_value=pd.Timestamp("2019-12-31 23:00").to_pydatetime(),
                      value=ev19.inicio.iloc[2].to_pydatetime(), step=pd.Timedelta(hours=1).to_pytimedelta(), format="DD/MM/YYYY HH:mm", key="f_fecha")
    base = H.loc[:pd.Timestamp(fecha)].tail(24 * 40)
    ultima = base.iloc[-1]
    cu1, cu2 = st.columns(2)
    up = cu1.selectbox("Unidad de presión", list(S.UNIDADES_PRESION), key="f_up")
    uq = cu2.selectbox("Unidad de caudal", list(S.UNIDADES_CAUDAL), key="f_uq")
    sensores_p = st.multiselect("Sensores de presión a ingresar", [c for c in H.columns if c not in S.CAUDALES], default=S.PRESIONES_EJEMPLO, key="f_sp")
    entradas = {}
    cols = st.columns(4)
    for i, s_ in enumerate(sensores_p + ["PUMP_1"]):
        es_q = s_ in S.CAUDALES
        v = ultima[s_] / (S.UNIDADES_CAUDAL[uq] if es_q else S.UNIDADES_PRESION[up])
        entradas[s_] = cols[i % 4].text_input(f"{s_} ({uq if es_q else up})", value=f"{v:.2f}", key=f"f_{s_}_{fecha}")
    st.caption("Borra un valor para simular un dato faltante.")
    if st.button("Validar y evaluar", type="primary"):
        filas, hay_error, nuevos = [], False, {}
        for s_, t in entradas.items():
            es_q = s_ in S.CAUDALES
            val, msg, nivel = S.validar_lectura(t, uq if es_q else up, "caudal" if es_q else "presion")
            filas.append({"Sensor": s_, "Valor ingresado": t, "En m / m³/h": None if val is None else round(val, 2), "Estado": {"ok": "✅ ok", "falta": "⚠️ faltante", "error": "❌ " + msg, "aviso": "⚠️ " + msg}[nivel]})
            hay_error |= nivel == "error"; nuevos[s_] = np.nan if val is None else val
        st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
        if hay_error:
            st.error("Corrige los valores marcados en rojo antes de evaluar.")
        else:
            h2 = base.copy()
            for s_, v in nuevos.items():
                h2.iloc[-1, h2.columns.get_loc(s_)] = v
            faltan = sum(np.isnan(v) for v in nuevos.values())
            if faltan:
                st.warning(f"{faltan} dato(s) faltante(s): esos sensores no entran en la evaluación.")
            r = S.evaluar_anomalia(h2)
            c1, c2, c3 = st.columns(3)
            with c1: ui.kpi("Anomalía", "🚨 Sí" if r["anomalia"] else "✅ No", f'modelo: {r["modelo"]}')
            with c2: ui.kpi("Puntuación", f'{r["puntuacion"]:.1f}', f'umbral {m[mejor]["umbral"]:.1f}')
            with c3: ui.kpi("Incertidumbre", f'{r["incertidumbre"]:.0%}', "alta cerca del umbral")
            st.json(r)

with t6:
    st.markdown("Función que el agente (Bloque D) llamará para saber si hay anomalía:")
    st.code("from src.ml.sensores import evaluar_anomalia\n"
            "evaluar_anomalia(serie)   # serie: DataFrame horario, 33 presiones (+ p227, p235, PUMP_1), al menos 16 días\n"
            '# -> {"anomalia": bool, "puntuacion": float, "incertidumbre": 0..1, "sensores_afectados": [...], "modelo": str}', language="python")
    st.markdown("- Con menos de 16 días de historia devuelve `anomalia: False` con incertidumbre 1.0.\n- La puntuación del baseline es el z robusto máximo entre sensores de presión; el umbral se guarda en `src/ml/resultados/mejor_modelo.json`.")
    st.json(S.evaluar_anomalia(historial().loc[:"2019-06-14"].tail(24 * 40)))

with t7:
    st.markdown("- La red es **simulada**: no hay sensores reales.\n- Solo 14 fugas en 2018 y 19 en 2019: las métricas tienen mucha incertidumbre.\n"
                "- Cuatro fugas de 2019 ya estaban activas el 1 de enero y no cuentan como eventos.\n- Las fotos del Bloque B no pertenecen a esta red: se combinan solo en el Bloque D.\n"
                "- La app apoya la decisión de un técnico; no confirma fugas.")
