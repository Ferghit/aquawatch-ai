"""Pasos 8-9: evalúa en val/test, fija el umbral de "no evaluable" y guarda ejemplos.

Uso: python -m src.vision.evaluate
Regla de decisión final:  evaluable = (clase != indeterminada) y (confianza >= umbral)
El umbral se elige SOLO con validación; el test se usa una vez para reportar.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

from .baseline import features
from .config import (BASELINE_PATH, CLASSES, EXT_DIR, MANIFEST, PROC_DIR, REPORTS_DIR, SEED,
                     THRESHOLD_PATH, WEIGHTS_PATH)
from .metrics import guardar_json, matriz_confusion, resumen
from .model import build_model, predict_proba

IDX_IND = CLASSES.index("indeterminada")


def decision(probs, umbral):
    """Devuelve (clase_final, evaluable). Confianza baja => se trata como indeterminada."""
    p = probs.argmax(1); conf = probs.max(1)
    evaluable = (p != IDX_IND) & (conf >= umbral)
    final = np.where(evaluable, p, IDX_IND)
    return final, evaluable, conf


def elegir_umbral(probs_val, y_val):
    grid = np.round(np.arange(0.30, 0.96, 0.05), 2)
    f1s = []
    for t in grid:
        fin, evalu, _ = decision(probs_val, t)
        f1 = f1_score(y_val, fin, labels=range(4), average="macro", zero_division=0)
        rechazo_validas = 1 - evalu[y_val != IDX_IND].mean()   # fotos buenas que se descartan
        f1s.append(f1 - 0.25 * rechazo_validas)
    f1s = np.array(f1s)
    mejores = grid[f1s >= f1s.max() - 1e-9]
    return round(float(np.median(mejores)), 3), grid, f1s


def bootstrap_ci(y, p, n=2000):
    rng = np.random.default_rng(SEED); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(f1_score(y[i], p[i], labels=range(4), average="macro", zero_division=0))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def montaje(items, titulo, ruta, cols=5):
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.4), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (path, cap) in zip(axs.ravel(), items):
        ax.imshow(Image.open(path)); ax.set_title(cap, fontsize=7)
    fig.suptitle(titulo); fig.tight_layout(); fig.savefig(ruta, dpi=110); plt.close(fig)


def main():
    df = pd.read_csv(MANIFEST)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu")); model.eval()

    def inferir(d, base=PROC_DIR):
        imgs = [Image.open(base / r).convert("RGB") for r in d.ruta]
        return predict_proba(model, imgs), np.array([CLASSES.index(c) for c in d.clase])

    pv, yv = inferir(df[df.split == "val"])
    pt, yt = inferir(df[df.split == "test"])
    umbral, grid, f1s = elegir_umbral(pv, yv)
    print("umbral elegido (validación):", umbral)
    guardar_json({"umbral_confianza": umbral, "elegido_con": "validacion",
                  "criterio": "maximiza macro-F1 de la decisión final en val menos 0.25 x fracción de fotos válidas descartadas; mediana si hay empates"},
                 THRESHOLD_PATH)

    nombres = np.array(CLASSES)
    res = {"umbral": umbral}
    for nombre, pr, y in (("val", pv, yv), ("test", pt, yt)):
        sin_umbral = nombres[pr.argmax(1)]
        fin, evalu, conf = decision(pr, umbral)
        res[nombre] = {
            "argmax_sin_umbral": resumen(nombres[y], sin_umbral),
            "con_umbral": resumen(nombres[y], nombres[fin]),
            "no_evaluable_%": float(1 - evalu.mean()),
            "no_evaluable_en_fotos_validas_%": float(1 - evalu[y != IDX_IND].mean()),
            "indeterminadas_detectadas_%": float((~evalu[y == IDX_IND]).mean()),
        }
        res[nombre]["con_umbral"]["matriz_confusion"] = matriz_confusion(
            nombres[y], nombres[fin], f"EfficientNet-B0 + umbral {umbral} ({nombre})",
            REPORTS_DIR / f"cm_efficientnet_{nombre}.png")
    res["test"]["macro_f1_IC95"] = bootstrap_ci(yt, decision(pt, umbral)[0])

    # curva umbral
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(grid, f1s, marker="o"); ax.axvline(umbral, color="r", ls="--", label=f"umbral={umbral}")
    ax.set_xlabel("umbral de confianza"); ax.set_ylabel("macro-F1 (val)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "curva_umbral.png", dpi=130); plt.close(fig)

    # curva de entrenamiento
    try:
        import json
        h = json.load(open(REPORTS_DIR / "historial_entrenamiento.json"))["historial"]
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot([x["epoca"] for x in h], [x["loss_train"] for x in h], label="loss train")
        ax.plot([x["epoca"] for x in h], [x["f1_val"] for x in h], label="macro-F1 val")
        ax.set_xlabel("época"); ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(REPORTS_DIR / "curvas_entrenamiento.png", dpi=130); plt.close(fig)
    except Exception as e:  # noqa
        print("sin historial:", e)

    # ejemplos: bien clasificados / errores / difíciles (test)
    dt = df[df.split == "test"].reset_index(drop=True)
    fin, evalu, conf = decision(pt, umbral)
    top2 = np.sort(pt, 1)[:, -2:]; margen = top2[:, 1] - top2[:, 0]
    filas = []
    for i, r in dt.iterrows():
        filas.append(dict(ruta=r.ruta, real=r.clase, pred_argmax=CLASSES[pt[i].argmax()],
                          pred_final=CLASSES[fin[i]], confianza=round(float(conf[i]), 3),
                          evaluable=bool(evalu[i]), margen=round(float(margen[i]), 3),
                          **{f"p_{c}": round(float(pt[i, k]), 3) for k, c in enumerate(CLASSES)}))
    tabla = pd.DataFrame(filas); tabla.to_csv(REPORTS_DIR / "predicciones_test.csv", index=False)
    cap = lambda t: f"real: {t.real}\npred: {t.pred_final} ({t.confianza:.2f})"
    ok = tabla[tabla.real == tabla.pred_final].sort_values("confianza", ascending=False)
    ok = pd.concat([ok[ok.real == c].head(2) for c in CLASSES])
    err = tabla[tabla.real != tabla.pred_final]
    dif = tabla[tabla.real == tabla.pred_final].sort_values("margen").head(5)
    montaje([(PROC_DIR / t.ruta, cap(t)) for t in ok.itertuples()], "Bien clasificadas (alta confianza)", REPORTS_DIR / "ejemplos_aciertos.png")
    montaje([(PROC_DIR / t.ruta, cap(t)) for t in err.itertuples()], "Errores en test", REPORTS_DIR / "ejemplos_errores.png")
    montaje([(PROC_DIR / t.ruta, cap(t)) for t in dif.itertuples()], "Casos difíciles (acierto con poco margen)", REPORTS_DIR / "ejemplos_dificiles.png")

    # posibles etiquetas erróneas (paso 3): predicción muy segura que contradice la etiqueta
    todo = df.reset_index(drop=True)
    pa, ya = inferir(todo)
    sosp = todo.assign(pred=[CLASSES[k] for k in pa.argmax(1)], conf=pa.max(1))
    sosp = sosp[(sosp.pred != sosp.clase) & (sosp.conf > 0.85)]
    sosp[["ruta", "split", "clase", "pred", "conf"]].to_csv(REPORTS_DIR / "revisar_etiquetas.csv", index=False)
    res["etiquetas_sospechosas_para_revisar"] = int(len(sosp))

    # comparación contra baseline
    base = joblib.load(BASELINE_PATH)
    Xb = np.stack([features(Image.open(PROC_DIR / r)) for r in dt.ruta])
    pb = base.predict(Xb)
    comp = pd.DataFrame([
        dict(modelo="Baseline (RF sobre color/brillo/nitidez)", **{k: v for k, v in resumen(dt.clase, pb).items() if isinstance(v, float)}),
        dict(modelo="EfficientNet-B0 (solo argmax)", **{k: v for k, v in res["test"]["argmax_sin_umbral"].items() if isinstance(v, float)}),
        dict(modelo=f"EfficientNet-B0 + umbral {umbral}", **{k: v for k, v in res["test"]["con_umbral"].items() if isinstance(v, float)}),
    ])
    comp.to_csv(REPORTS_DIR / "comparacion_test.csv", index=False)
    print(comp.round(3).to_string(index=False))

    # test externo (fotos propias del equipo), si existe
    ext = [(c, p) for c in CLASSES for p in sorted((EXT_DIR / c).glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")] if EXT_DIR.exists() else []
    if ext:
        pe = predict_proba(model, [Image.open(p).convert("RGB") for _, p in ext])
        ye = np.array([CLASSES.index(c) for c, _ in ext])
        fe, _, _ = decision(pe, umbral)
        res["test_externo"] = resumen(nombres[ye], nombres[fe])
        res["test_externo"]["matriz_confusion"] = matriz_confusion(nombres[ye], nombres[fe], "Test externo (fotos propias)", REPORTS_DIR / "cm_externo.png")
    guardar_json(res, REPORTS_DIR / "metricas_efficientnet.json")


if __name__ == "__main__":
    main()
