"""Construye búsqueda léxica local y, opcionalmente, embeddings OpenAI."""

from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.rag.ingesta import FRAGMENTOS, INDICE, INFORME, extraer_fragmentos, guardar_fragmentos, leer_fragmentos

MODELO_EMBEDDING = "text-embedding-3-small"


def firma(fragmentos: list[dict]) -> str:
    return hashlib.sha256("\n".join(f["id"] for f in fragmentos).encode("utf-8")).hexdigest()


def construir_indice(con_embeddings: bool = False, reextraer: bool = False) -> dict:
    if reextraer or not FRAGMENTOS.is_file():
        fragmentos, informe = extraer_fragmentos()
        guardar_fragmentos(fragmentos, informe)
    else:
        fragmentos = leer_fragmentos()
    if not fragmentos:
        raise RuntimeError("No hay texto extraíble en los PDF de data/manuales/originales.")
    INDICE.mkdir(parents=True, exist_ok=True)

    vectorizador = TfidfVectorizer(
        strip_accents="unicode", lowercase=True, ngram_range=(1, 2),
        sublinear_tf=True, max_features=100_000,
    )
    matriz = vectorizador.fit_transform([f["texto"] for f in fragmentos])
    joblib.dump(vectorizador, INDICE / "tfidf.joblib")
    (INDICE / "fragmentos.jsonl").write_text(
        "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in fragmentos), encoding="utf-8"
    )

    semantic_ready = False
    embedding_error = None
    if con_embeddings and not os.getenv("OPENAI_API_KEY"):
        embedding_error = "Falta OPENAI_API_KEY; se conservó el índice local TF-IDF."
    elif con_embeddings:
        try:
            from langchain_openai import OpenAIEmbeddings
            embedder = OpenAIEmbeddings(model=MODELO_EMBEDDING)
            vectores = embedder.embed_documents([f["texto"] for f in fragmentos])
            np.savez_compressed(
                INDICE / "embeddings.npz",
                vectores=np.asarray(vectores, dtype=np.float32),
                modelo=np.asarray(MODELO_EMBEDDING),
                firma=np.asarray(firma(fragmentos)),
            )
            semantic_ready = True
        except Exception as exc:
            embedding_error = f"No se pudieron crear embeddings: {exc}"

    manifiesto = {
        "fragmentos": len(fragmentos),
        "terminos_tfidf": len(vectorizador.vocabulary_),
        "firma": firma(fragmentos),
        "embedding_model": MODELO_EMBEDDING if semantic_ready else None,
        "semantic_ready": semantic_ready,
        "embedding_error": embedding_error,
        "modo_lexico": True,
    }
    if INFORME.is_file():
        manifiesto["extraccion"] = json.loads(INFORME.read_text(encoding="utf-8"))
    (INDICE / "manifest.json").write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifiesto


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrae documentos e indexa fragmentos del manual.")
    parser.add_argument(
        "--embeddings", action="store_true",
        help="Crear embeddings OpenAI. Requiere OPENAI_API_KEY y realiza llamadas de API facturables.",
    )
    argumentos = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv()
    resultado = construir_indice(con_embeddings=argumentos.embeddings, reextraer=True)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
