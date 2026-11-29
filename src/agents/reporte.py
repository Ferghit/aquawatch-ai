"""Bloque D · Generador de reporte Markdown descargable."""
from __future__ import annotations

from datetime import datetime, timezone


def generar_reporte_md(estado: dict) -> str:
    """Genera un reporte Markdown a partir del estado final del agente.

    Parameters
    ----------
    estado : dict  Estado final del grafo (EstadoAgente).

    Returns
    -------
    str  Texto Markdown listo para descargar.
    """
    ahora = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lineas: list[str] = []

    def L(*args: str) -> None:
        lineas.extend(args)

    L(
        "# AquaWatch AI · Reporte de Inspección",
        f"**Generado:** {ahora}  ",
        f"**Solicitud:** {estado.get('solicitud', '—')}",
        "",
    )

    # --- Alerta de anomalía ---
    ra = estado.get("resultado_anomalia") or {}
    L("## 1. Alerta de Sensores")
    if ra.get("anomalia"):
        L(
            f"🔴 **ANOMALÍA DETECTADA** · Puntuación: `{ra.get('puntuacion', 0):.3f}`  ",
            f"Incertidumbre: `{ra.get('incertidumbre', 1):.2f}` · Modelo: `{ra.get('modelo', '—')}`  ",
        )
        afect = ra.get("sensores_afectados") or []
        if afect:
            L(f"Sensores afectados: {', '.join(afect)}")
    else:
        L("🟢 Sin anomalía detectada en la serie de sensores.")
    L("")

    # --- Hallazgo visual ---
    hv = estado.get("hallazgo_visual") or {}
    L("## 2. Hallazgo Visual")
    if hv:
        evaluable = hv.get("evaluable", False)
        if evaluable:
            L(
                f"**Clase:** {hv.get('etiqueta', hv.get('clase', '—'))}  ",
                f"**Confianza:** `{hv.get('confianza', 0):.1%}`  ",
                f"**Modelo:** `{hv.get('modelo', '—')}`",
            )
        else:
            motivo = hv.get("motivo") or hv.get("error") or "desconocido"
            L(f"⚠️ Imagen no evaluable — {motivo}")
            if hv.get("error"):
                L(f"Error: `{hv['error']}`")
    else:
        L("No se analizó imagen (no se proporcionó o no correspondía).")
    L("")

    # --- Plan de inspección ---
    L("## 3. Pasos de Inspección")
    pasos: list[str] = estado.get("pasos_inspeccion") or []
    if pasos:
        for i, paso in enumerate(pasos, 1):
            L(f"{i}. {paso}")
    else:
        L("No se generó un plan de inspección (sin anomalía o sin respaldo documental).")
    L("")

    # --- Fuentes ---
    L("## 4. Fuentes Documentales")
    frags = estado.get("fragmentos_manual") or []
    if frags:
        citas_vistas: set[str] = set()
        for f in frags:
            cita = f.get("cita") or f.get("titulo", "Sin cita")
            if cita not in citas_vistas:
                citas_vistas.add(cita)
                pagina = f.get("pagina_pdf") or f.get("pagina", "—")
                L(f"- {cita} · p. {pagina}")
    else:
        L("No se recuperaron fragmentos del manual.")
    L("")

    # --- Errores del flujo ---
    errores: list[str] = estado.get("errores") or []
    if errores:
        L("## 5. Advertencias del Agente")
        for e in errores:
            L(f"- ⚠️ {e}")
        L("")

    # --- Traza ---
    L("## 6. Traza de Ejecución")
    L("| Nodo | Herramienta | Tiempo (ms) | Resumen |")
    L("|---|---|---|---|")
    for t in (estado.get("traza") or []):
        nodo = t.get("nodo", "—")
        herr = t.get("herramienta", "—")
        ms = t.get("ms", 0)
        resumen = t.get("resultado_resumen", "—")
        L(f"| {nodo} | {herr} | {ms:.0f} | {resumen} |")
    L("")

    L("---")
    L("*Reporte generado por AquaWatch AI · Grupo 05 · UNT 2026-II. "
      "Red simulada BattLeDIM (L-Town). No sustituye inspección instrumental.*")

    return "\n".join(lineas)
