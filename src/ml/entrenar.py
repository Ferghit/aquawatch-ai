"""Entrena y evalua: baseline por franja horaria, IsolationForest y RandomForest.
Entrena y valida con 2018 (validacion cruzada por bloques con purga); prueba final con 2019, sin tocarla antes."""
import json
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from . import sensores as S

MAX_FA_ANIO = 10        # presupuesto de falsas alarmas (episodios/anio) para fijar umbrales con 2018
PURGA_DIAS = 7          # dias descartados del entrenamiento alrededor de cada bloque de validacion
COLS = ["z_max", "z_top3", "z_media", "z_desv", "n_sobre_3", "zq_max"]


def _pipe(modelo):
    return Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler()), ("modelo", modelo)])


def _rf():
    return _pipe(RandomForestClassifier(n_estimators=150, min_samples_leaf=20, class_weight="balanced", random_state=0, n_jobs=-1))


def bloques_purgados(indice, n_bloques=6, purga_dias=PURGA_DIAS):
    """Validacion por bloques de fechas contiguos. Se quitan del entrenamiento `purga_dias` antes y despues del bloque,
    para no mezclar datos contiguos de un mismo evento entre entrenamiento y validacion."""
    cortes = np.array_split(np.arange(len(indice)), n_bloques)
    for te in cortes:
        t0, t1 = indice[te[0]], indice[te[-1]]
        tr = np.where((indice < t0 - pd.Timedelta(days=purga_dias)) | (indice > t1 + pd.Timedelta(days=purga_dias)))[0]
        yield tr, te


def main():
    S.RESULTADOS.mkdir(exist_ok=True)
    p18, f18, l18 = S.cargar_anio(2018); p19, f19, l19 = S.cargar_anio(2019)
    e18, e19 = S.tabla_eventos(l18), S.tabla_eventos(l19)
    x = pd.concat([pd.concat([p18, f18], axis=1), pd.concat([p19, f19], axis=1)])
    z = S.puntuaciones(x); X = S.caracteristicas(z)
    ok18 = X.loc[p18.index].dropna(subset=["z_max"]); ok19 = X.loc[p19.index].dropna(subset=["z_max"])
    y18 = S.etiquetas(ok18.index, e18)

    # 1) baseline por franja: z_max de presiones
    u_b = S.umbral_para_falsas_alarmas(ok18["z_max"], e18, MAX_FA_ANIO, np.arange(2, 12.1, 0.5))
    b18, b19 = ok18["z_max"], ok19["z_max"]

    # 2) IsolationForest (sin etiquetas)
    iso = _pipe(IsolationForest(n_estimators=200, random_state=0)).fit(ok18[COLS])
    i18 = pd.Series(-iso.score_samples(ok18[COLS]) if hasattr(iso, "score_samples") else 0, index=ok18.index)
    i19 = pd.Series(-iso.score_samples(ok19[COLS]), index=ok19.index)
    u_i = S.umbral_para_falsas_alarmas(i18, e18, MAX_FA_ANIO, np.quantile(i18, np.linspace(0.5, 0.999, 120)))

    # 3) RandomForest (supervisado) con validacion por bloques purgados
    oof = pd.Series(0.0, index=ok18.index)
    for tr, te in bloques_purgados(ok18.index):
        oof.iloc[te] = _rf().fit(ok18[COLS].iloc[tr], y18.iloc[tr]).predict_proba(ok18[COLS].iloc[te])[:, 1]
    rf = _rf().fit(ok18[COLS], y18)
    r19 = pd.Series(rf.predict_proba(ok19[COLS])[:, 1], index=ok19.index)
    u_r = S.umbral_para_falsas_alarmas(oof, e18, MAX_FA_ANIO, np.linspace(0.05, 0.99, 95))

    res = {
        "baseline": {"umbral": u_b, "validacion_2018": S.evaluar_eventos(b18, e18, u_b), "prueba_2019": S.evaluar_eventos(b19, e19, u_b)},
        "isolation_forest": {"umbral": u_i, "validacion_2018": S.evaluar_eventos(i18, e18, u_i), "prueba_2019": S.evaluar_eventos(i19, e19, u_i)},
        "random_forest": {"umbral": u_r, "validacion_2018": S.evaluar_eventos(oof, e18, u_r), "prueba_2019": S.evaluar_eventos(r19, e19, u_r)},
        "notas": {"presupuesto_falsas_alarmas_por_anio": MAX_FA_ANIO, "ventana_deteccion_h": S.VENTANA_H, "purga_dias": PURGA_DIAS,
                  "eventos_2018": len(e18), "eventos_2019": len(e19), "variables": COLS},
    }
    # mejor modelo = mayor F1 en VALIDACION 2018 (la prueba 2019 no interviene en la eleccion)
    mejor = max(["baseline", "isolation_forest", "random_forest"], key=lambda k: res[k]["validacion_2018"]["f1"])
    res["mejor_modelo"] = mejor
    json.dump(res, open(S.RESULTADOS / "metricas.json", "w"), indent=2, default=float)
    json.dump({"nombre": mejor, "umbral": res[mejor]["umbral"]}, open(S.RESULTADOS / "mejor_modelo.json", "w"))
    if mejor != "baseline":
        joblib.dump({"pipeline": rf if mejor == "random_forest" else iso, "cols": COLS}, S.RESULTADOS / "modelo.joblib", compress=3)
    pd.DataFrame({"baseline": b19, "isolation_forest": i19, "random_forest": r19}).to_csv(S.RESULTADOS / "scores_2019.csv")
    pd.DataFrame({"baseline": b18, "isolation_forest": i18, "random_forest": oof}).to_csv(S.RESULTADOS / "scores_2018.csv")
    e19.to_csv(S.RESULTADOS / "eventos_2019.csv", index=False); e18.to_csv(S.RESULTADOS / "eventos_2018.csv", index=False)
    return res


if __name__ == "__main__":
    import pprint; pprint.pprint(main())
