"""tests/test_agente.py · Pruebas del Bloque D (Agente e Integración).

Cubre:
- Rutas del grafo: sin anomalía, con anomalía, foto no evaluable, incertidumbre alta.
- Errores: archivo inválido, modelo sin cargar (monkeypatch), índice del manual ausente.
- Entrada inválida.
- Falla de API simulada.
- Tiempos de respuesta por escenario.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.agents.grafo import compilar_grafo, UMBRAL_INCERTIDUMBRE
from src.agents.nodos import (
    nodo_ingestar_sensores,
    nodo_detectar_anomalia,
    nodo_analizar_foto,
    nodo_recuperar_manual,
    nodo_proponer_inspeccion,
    nodo_validar_tecnico,
)
from src.agents.registro import registrar_orden_inspeccion
from src.agents.reporte import generar_reporte_md

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RAIZ = Path(__file__).resolve().parents[1]
TIEMPOS: dict[str, float] = {}   # acumulado por nombre de test


def _serie(dias: int = 20, caida: float = 0.0) -> pd.DataFrame:
    """Genera una serie sintética de presiones horarias."""
    idx = pd.date_range("2019-03-01", periods=24 * dias, freq="1h")
    rng = np.random.default_rng(42)
    base = 40.0 + 2.0 * np.sin(2 * np.pi * idx.hour / 24)
    df = pd.DataFrame(
        {f"n{i}": base + rng.normal(0, 0.05, len(idx)) for i in range(5)},
        index=idx,
    )
    df.iloc[-24:] -= caida
    return df


def _estado_base(**kwargs) -> dict:
    """Estado mínimo válido para invocar el grafo."""
    base = {
        "solicitud": "Prueba automática",
        "serie_sensores": None,
        "ruta_foto": None,
        "resultado_anomalia": None,
        "hallazgo_visual": None,
        "fragmentos_manual": None,
        "pasos_inspeccion": None,
        "herramientas_llamadas": [],
        "incertidumbre": 0.0,
        "aprobacion": None,
        "intentos_foto": 0,
        "detenido": False,
        "errores": [],
        "traza": [],
        "orden_registrada": None,
    }
    base.update(kwargs)
    return base


def _medir(nombre: str):
    """Context manager que mide el tiempo del bloque y lo guarda en TIEMPOS."""
    class _Timer:
        def __enter__(self):
            self._t0 = time.perf_counter()
            return self
        def __exit__(self, *_):
            TIEMPOS[nombre] = round((time.perf_counter() - self._t0) * 1000, 1)
    return _Timer()


# ---------------------------------------------------------------------------
# 1. Ruta sin anomalía → grafo termina en END sin alerta
# ---------------------------------------------------------------------------

def test_ruta_sin_anomalia():
    """Serie normal → anomalía=False → grafo termina sin alerta."""
    with _medir("ruta_sin_anomalia"):
        grafo = compilar_grafo()
        estado = grafo.invoke(_estado_base(serie_sensores=_serie(dias=20, caida=0.0)))

    ra = estado.get("resultado_anomalia") or {}
    assert ra.get("anomalia") is False
    # El grafo terminó antes de proponer inspección
    assert not estado.get("pasos_inspeccion")
    # La traza debe incluir al menos ingestar y detectar
    nodos_traza = [t["nodo"] for t in (estado.get("traza") or [])]
    assert "ingestar_sensores" in nodos_traza
    assert "detectar_anomalia" in nodos_traza
    # Sin anomalía, no debe haber nodo analizar_foto
    assert "analizar_foto" not in nodos_traza


# ---------------------------------------------------------------------------
# 2. Ruta con anomalía → flujo completo
# ---------------------------------------------------------------------------

def test_ruta_con_anomalia():
    """Serie con caída de presión → anomalía=True → flujo hasta validar_tecnico."""
    with _medir("ruta_con_anomalia"):
        grafo = compilar_grafo()
        estado = grafo.invoke(
            _estado_base(serie_sensores=_serie(dias=20, caida=3.0))
        )

    ra = estado.get("resultado_anomalia") or {}
    assert ra.get("anomalia") is True

    nodos_traza = [t["nodo"] for t in (estado.get("traza") or [])]
    # Debe haber pasado por pedir_foto y analizar_foto
    assert "pedir_foto" in nodos_traza
    assert "analizar_foto" in nodos_traza
    assert "recuperar_manual" in nodos_traza
    assert "proponer_inspeccion" in nodos_traza
    assert "validar_tecnico" in nodos_traza


# ---------------------------------------------------------------------------
# 3. Foto no evaluable → registrada en errores, flujo continúa
# ---------------------------------------------------------------------------

def test_foto_no_evaluable():
    """Imagen no válida → evaluable=False registrado, flujo no se rompe."""
    with _medir("foto_no_evaluable"):
        grafo = compilar_grafo()
        estado = grafo.invoke(
            _estado_base(
                serie_sensores=_serie(dias=20, caida=3.0),
                ruta_foto="archivo_que_no_existe.jpg",
            )
        )

    hv = estado.get("hallazgo_visual") or {}
    assert hv.get("evaluable") is False
    # Los errores deben contener algo sobre la foto
    errores = estado.get("errores") or []
    assert any("visual" in e.lower() or "imagen" in e.lower() or "foto" in e.lower()
               or "válido" in e.lower() or "error" in e.lower()
               for e in errores)
    # El grafo no se rompió: hay traza
    assert len(estado.get("traza") or []) > 0


# ---------------------------------------------------------------------------
# 4. Incertidumbre alta → agente se detiene y explica
# ---------------------------------------------------------------------------

def test_incertidumbre_alta():
    """Forzamos incertidumbre > UMBRAL en proponer_inspeccion."""
    # Creamos un estado que llega a proponer_inspeccion con incertidumbre alta
    estado = _estado_base(
        incertidumbre=UMBRAL_INCERTIDUMBRE + 0.05,
        fragmentos_manual=[],
    )
    resultado = nodo_proponer_inspeccion(estado)

    assert resultado.get("detenido") is True
    assert resultado.get("pasos_inspeccion") == []
    errores = resultado.get("errores") or []
    assert any("incertidumbre" in e.lower() or "umbral" in e.lower() for e in errores)


# ---------------------------------------------------------------------------
# 5. Error: archivo de foto inválido
# ---------------------------------------------------------------------------

def test_error_archivo_invalido():
    """ruta_foto apunta a un .txt → evaluable=False, error registrado."""
    with _medir("error_archivo_invalido"):
        # Crea un archivo temporal que no es imagen
        tmp = RAIZ / "outputs" / "_test_no_imagen.txt"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text("esto no es una imagen", encoding="utf-8")

        try:
            estado = _estado_base(ruta_foto=str(tmp))
            resultado = nodo_analizar_foto(estado)
        finally:
            tmp.unlink(missing_ok=True)

    hv = resultado.get("hallazgo_visual") or {}
    assert hv.get("evaluable") is False
    assert hv.get("error") is not None
    errores = resultado.get("errores") or []
    assert len(errores) > 0


# ---------------------------------------------------------------------------
# 6. Error: modelo sin cargar (monkeypatch)
# ---------------------------------------------------------------------------

def test_modelo_sin_cargar(monkeypatch):
    """Simula que analizar_inspeccion_visual falla al cargar el modelo."""
    def _mock_analizar(ruta):
        return {
            "clase": None,
            "etiqueta": None,
            "confianza": 0.0,
            "evaluable": False,
            "clase_modelo": None,
            "probabilidades": {},
            "umbral": None,
            "motivo": "error",
            "modelo": "efficientnet-b0",
            "error": "Modelo no disponible: simulación de fallo",
        }

    with _medir("modelo_sin_cargar"):
        monkeypatch.setattr(
            "src.agents.nodos.analizar_inspeccion_visual", _mock_analizar
        )
        estado = _estado_base(
            serie_sensores=_serie(dias=20, caida=3.0),
            ruta_foto="cualquier_foto.jpg",
        )
        grafo = compilar_grafo()
        resultado = grafo.invoke(estado)

    hv = resultado.get("hallazgo_visual") or {}
    assert hv.get("evaluable") is False
    assert "Modelo no disponible" in (hv.get("error") or "")
    # El flujo no se rompió
    assert len(resultado.get("traza") or []) > 0


# ---------------------------------------------------------------------------
# 7. Error: índice del manual ausente (monkeypatch)
# ---------------------------------------------------------------------------

def test_indice_manual_ausente(monkeypatch):
    """Simula que consultar_manual_mantenimiento devuelve hay_evidencia=False."""
    def _mock_manual(consulta, top_k=4):
        return {
            "hay_evidencia": False,
            "fragmentos": [],
            "metodo": "lexico_tfidf",
            "error": "Índice no construido: falta data/manuales/originales/",
        }

    with _medir("indice_manual_ausente"):
        monkeypatch.setattr(
            "src.agents.nodos.consultar_manual_mantenimiento", _mock_manual
        )
        estado = _estado_base()
        resultado = nodo_recuperar_manual(estado)

    assert resultado.get("fragmentos_manual") == []
    errores = resultado.get("errores") or []
    assert any("manual" in e.lower() or "evidencia" in e.lower() for e in errores)
    # No lanzó excepción: hay traza
    assert len(resultado.get("traza") or []) > 0


# ---------------------------------------------------------------------------
# 8. Entrada inválida: serie=None
# ---------------------------------------------------------------------------

def test_entrada_invalida_serie_none():
    """serie_sensores=None → estado válido, no excepción, anomalía=False."""
    with _medir("entrada_invalida"):
        grafo = compilar_grafo()
        estado = grafo.invoke(_estado_base(serie_sensores=None))

    ra = estado.get("resultado_anomalia") or {}
    assert ra.get("anomalia") is False
    assert ra.get("incertidumbre") == 1.0
    # No lanzó excepción
    assert isinstance(estado.get("errores"), list)


# ---------------------------------------------------------------------------
# 9. Falla de API simulada (monkeypatch en evaluar_anomalia)
# ---------------------------------------------------------------------------

def test_falla_api_simulada(monkeypatch):
    """evaluar_anomalia lanza RuntimeError → capturado en errores, flujo continúa."""
    def _mock_evaluar(serie):
        raise RuntimeError("Error de API simulado")

    with _medir("falla_api_simulada"):
        monkeypatch.setattr("src.agents.nodos.evaluar_anomalia", _mock_evaluar)
        estado = _estado_base(serie_sensores=_serie(dias=20))
        resultado = nodo_detectar_anomalia(estado)

    errores = resultado.get("errores") or []
    assert any("Error de API simulado" in e or "evaluar_anomalia" in e for e in errores)
    ra = resultado.get("resultado_anomalia") or {}
    assert ra.get("anomalia") is False   # valor seguro por defecto


# ---------------------------------------------------------------------------
# 10. Reporte descargable
# ---------------------------------------------------------------------------

def test_generar_reporte():
    """El reporte Markdown contiene las secciones esperadas."""
    estado = _estado_base(
        solicitud="Prueba de reporte",
        resultado_anomalia={"anomalia": True, "puntuacion": 4.2, "incertidumbre": 0.3,
                            "sensores_afectados": ["n1", "n4"], "modelo": "baseline"},
        hallazgo_visual={"clase": "corrosion", "etiqueta": "Corrosión visible",
                         "confianza": 0.87, "evaluable": True,
                         "clase_modelo": "corrosion", "probabilidades": {},
                         "umbral": 0.35, "motivo": None, "modelo": "efficientnet-b0",
                         "error": None},
        pasos_inspeccion=["Verificar la tubería n1", "Registrar la medición"],
        fragmentos_manual=[{"cita": "MVCS (2022), p. 10", "texto": "texto de prueba",
                             "pagina_pdf": 10, "titulo": "MVCS", "autor": "MVCS",
                             "anio": 2022}],
        traza=[{"nodo": "ingestar_sensores", "herramienta": "—",
                "ms": 1.2, "entrada_resumen": "test", "resultado_resumen": "ok"}],
    )
    md = generar_reporte_md(estado)
    assert "AquaWatch AI" in md
    assert "Alerta de Sensores" in md
    assert "Pasos de Inspección" in md
    assert "Fuentes" in md
    assert "Traza" in md


# ---------------------------------------------------------------------------
# 11. Registro de orden en simulación
# ---------------------------------------------------------------------------

def test_registrar_orden_simulacion(tmp_path, monkeypatch):
    """La orden se guarda en el archivo JSON-Lines."""
    archivo = tmp_path / "ordenes.json"
    monkeypatch.setattr("src.agents.registro.ARCHIVO_ORDENES", archivo)

    orden = registrar_orden_inspeccion(
        solicitud="Prueba",
        sensores_afectados=["n1"],
        hallazgo_visual="Corrosión visible",
        pasos=["Paso 1"],
        fuentes=["Cita 1"],
        puntuacion_anomalia=4.2,
        confianza_visual=0.87,
    )

    assert orden.get("simulacion") is True
    assert archivo.exists()
    linea = json.loads(archivo.read_text(encoding="utf-8").strip())
    assert linea["solicitud"] == "Prueba"
    assert linea["sensores_afectados"] == ["n1"]


# ---------------------------------------------------------------------------
# 12. Reintento sin foto nueva no reanaliza en vano ni vuelca bytes en traza
# ---------------------------------------------------------------------------

def test_reintento_sin_foto_nueva_no_reanaliza_y_bytes_en_traza(monkeypatch):
    """Con foto no evaluable y sin foto nueva, no se reanaliza ni se vuelcan bytes."""
    import io
    from PIL import Image

    llamadas = []

    def _mock_analizar(ruta):
        llamadas.append(type(ruta).__name__)
        return {
            "clase": "indeterminada",
            "etiqueta": "Imagen indeterminada",
            "confianza": 0.2,
            "evaluable": False,
            "clase_modelo": "indeterminada",
            "probabilidades": {},
            "umbral": 0.35,
            "motivo": "imagen indeterminada",
            "modelo": "efficientnet-b0",
            "error": None,
        }

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf, format="JPEG")
    foto_bytes = buf.getvalue()

    monkeypatch.setattr("src.agents.nodos.analizar_inspeccion_visual", _mock_analizar)
    grafo = compilar_grafo()
    estado = grafo.invoke(
        _estado_base(
            serie_sensores=_serie(dias=20, caida=3.0),
            ruta_foto=foto_bytes,
        )
    )

    # Solo se analizó una vez (no se reintentó en vano con la misma imagen)
    assert len(llamadas) == 1
    assert any(
        t["nodo"] == "pedir_foto" and "no se aportó foto nueva" in t["resultado_resumen"].lower()
        for t in estado["traza"]
    )
    # No se volcaron bytes crudos en entrada_resumen
    assert all("b'\\xff" not in t["entrada_resumen"] for t in estado["traza"])
    assert any("bytes" in t["entrada_resumen"] for t in estado["traza"])


# ---------------------------------------------------------------------------
# Guardar tiempos al finalizar la sesión de pruebas
# ---------------------------------------------------------------------------

def pytest_sessionfinish(session, exitstatus):
    """Hook de pytest: guarda los tiempos en outputs/tiempos_tests.json."""
    if not TIEMPOS:
        return
    destino = RAIZ / "outputs" / "tiempos_tests.json"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(
        json.dumps(TIEMPOS, indent=2, ensure_ascii=False), encoding="utf-8"
    )
