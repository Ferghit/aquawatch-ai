"""Extracción reproducible de documentos, manteniendo una fila por página."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANUALES = ROOT / "data" / "manuales"
ORIGINALES = MANUALES / "originales"
INDICE = MANUALES / "indice"
FUENTES = MANUALES / "fuentes.json"
FRAGMENTOS = INDICE / "fragmentos.jsonl"
INFORME = INDICE / "informe_extraccion.json"
TAMANO_FRAGMENTO = 1200
SOLAPAMIENTO = 180


def _normalizar(texto: str) -> str:
    texto = texto.replace("\x00", " ")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def _separar(texto: str, tamano: int = TAMANO_FRAGMENTO, overlap: int = SOLAPAMIENTO):
    """Divide por límites de frase/párrafo y solapa para conservar contexto."""
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto):
            corte = max(texto.rfind("\n", inicio, fin), texto.rfind(". ", inicio, fin))
            if corte > inicio + tamano // 2:
                fin = corte + (1 if texto[corte] == "\n" else 2)
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            yield fragmento
        if fin >= len(texto):
            break
        inicio = max(fin - overlap, inicio + 1)


def _leer_paginas_transcritas(ruta: Path) -> list[tuple[int, str]]:
    """Lee una transcripción por página que conserva marcadores PÁGINA n."""
    texto = ruta.read_text(encoding="utf-8-sig")
    partes = re.split(r"(?m)^=+\s*PÁGINA\s+(\d+)\s*=+\s*$", texto)
    paginas = [
        (int(partes[i]), partes[i + 1])
        for i in range(1, len(partes) - 1, 2)
    ]
    numeros = [numero for numero, _ in paginas]
    if not paginas or numeros != list(range(1, len(paginas) + 1)):
        raise ValueError(f"La transcripción OCR no tiene páginas consecutivas: {ruta.name}")
    return paginas


def cargar_fuentes() -> list[dict[str, Any]]:
    return json.loads(FUENTES.read_text(encoding="utf-8"))


def extraer_fragmentos() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lee los PDF locales y devuelve fragmentos con documento y páginas."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Falta pypdf. Instala las dependencias del proyecto.") from exc

    fragmentos: list[dict[str, Any]] = []
    informe: dict[str, Any] = {"fuentes": [], "paginas_sin_texto": []}
    for fuente in cargar_fuentes():
        if not fuente.get("incluir", False):
            informe["fuentes"].append({
                "id": fuente["id"], "archivo": fuente["archivo"], "estado": "excluido",
                "nota": fuente.get("nota_extraccion", "Desactivado en la configuración de fuentes."),
            })
            continue
        ruta_ocr = ORIGINALES / fuente["archivo_texto_ocr"] if fuente.get("archivo_texto_ocr") else None
        ruta = ORIGINALES / fuente["archivo"]
        if ruta_ocr and ruta_ocr.is_file():
            paginas = _leer_paginas_transcritas(ruta_ocr)
            total_paginas = len(paginas)
            metodo_extraccion = "transcripcion_asistida_ia_con_paginas"
            etiquetas = []
        elif ruta.is_file():
            reader = PdfReader(str(ruta))
            try:
                etiquetas = reader.page_labels
            except Exception:
                etiquetas = []
            paginas = [(i + 1, pagina.extract_text() or "") for i, pagina in enumerate(reader.pages)]
            total_paginas = len(reader.pages)
            metodo_extraccion = "pdf_texto"
        else:
            informe["fuentes"].append({"id": fuente["id"], "estado": "falta_pdf", "archivo": fuente["archivo"]})
            continue
        antes = len(fragmentos)
        paginas_con_texto = 0
        for indice_pagina, texto_pagina in paginas:
            texto = _normalizar(texto_pagina)
            if len(texto) < 30:
                informe["paginas_sin_texto"].append({"fuente_id": fuente["id"], "pagina_pdf": indice_pagina})
                continue
            paginas_con_texto += 1
            etiqueta = etiquetas[indice_pagina - 1] if indice_pagina - 1 < len(etiquetas) else ""
            for numero_fragmento, contenido in enumerate(_separar(texto)):
                digest = hashlib.sha1(
                    f"{fuente['id']}:{indice_pagina}:{numero_fragmento}:{contenido}".encode("utf-8")
                ).hexdigest()[:16]
                fragmentos.append({
                    "id": digest,
                    "fuente_id": fuente["id"],
                    "titulo": fuente["titulo"],
                    "autor": fuente["autor"],
                    "anio": fuente["anio"],
                    "alcance": fuente["alcance"],
                    "prioridad": fuente["prioridad"],
                    "nota_calidad": fuente.get("nota_calidad", ""),
                    "url": fuente["url"],
                    "licencia": fuente["licencia"],
                    "pagina_pdf": indice_pagina,
                    "etiqueta_pagina": str(etiqueta) if etiqueta else "",
                    "fragmento": numero_fragmento,
                    "texto": contenido,
                })
        informe["fuentes"].append({
            "id": fuente["id"],
            "archivo": fuente["archivo"],
            "paginas_pdf": total_paginas,
            "paginas_con_texto": paginas_con_texto,
            "fragmentos": len(fragmentos) - antes,
            "metodo_extraccion": metodo_extraccion,
            "nota_calidad": fuente.get("nota_calidad", ""),
            "estado": "extraido" if len(fragmentos) > antes else "sin_texto_extraible",
        })
    return fragmentos, informe


def guardar_fragmentos(fragmentos: list[dict[str, Any]], informe: dict[str, Any] | None = None) -> None:
    INDICE.mkdir(parents=True, exist_ok=True)
    with FRAGMENTOS.open("w", encoding="utf-8") as salida:
        for fragmento in fragmentos:
            salida.write(json.dumps(fragmento, ensure_ascii=False) + "\n")
    if informe is not None:
        INFORME.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")


def leer_fragmentos() -> list[dict[str, Any]]:
    if not FRAGMENTOS.is_file():
        fragmentos, informe = extraer_fragmentos()
        guardar_fragmentos(fragmentos, informe)
        return fragmentos
    return [json.loads(linea) for linea in FRAGMENTOS.read_text(encoding="utf-8").splitlines() if linea.strip()]
