# AquaWatch AI · Grupo 05 · Sistemas Inteligentes (UNT 2026-II)

Detecta anomalías en una red de agua con sensores, revisa fotos de inspección y propone qué inspeccionar, con validación de una persona. Todo se entrega en **Streamlit**.

## Cómo correr la app
```
pip install -r requirements.txt
python -m src.ml.entrenar        # entrena y guarda src/ml/resultados/ (tarda unos minutos)
python -m streamlit run app.py   # el Bloque B ya trae sus pesos en src/vision/resultados/ (no hace falta reentrenar)
```
Pruebas: `python -m pytest tests`

## Carpetas
| Carpeta | Contenido |
|---|---|
| `app.py`, `Inicio.py`, `pages/` | Aplicación: Inicio y Bloques A, B, C, D |
| `src/ml` | Bloque A (Persona 1): datos, modelos, `evaluar_anomalia` |
| `src/vision` | Bloque B (Persona 2): datos, modelos, `analizar_inspeccion_visual` |
| `src/rag`, `src/agents` | Bloques C, D (vacíos por ahora) |
| `tests/` | Pruebas |
| `ui.py` | Estilos y componentes comunes de las páginas |

## Datos del Bloque A
BattLeDIM (L-Town, red **simulada**): 33 sensores de presión y 3 de caudal cada 5 min, años 2018 y 2019, más las fugas por tubería.
Los CSV deben estar en `data/sensores/` (o define `AQUAWATCH_DATA`, o déjalos en `../DATA SET - 1`).
Se usa 2018 para entrenar y validar (por bloques de fechas con purga de 7 días) y 2019 como prueba final.
Fuente: http://battledim.ucy.ac.cy/ (ver licencia en la página del dataset).

## Función para el agente (Persona 2 y Bloque D)
```python
from src.ml.sensores import evaluar_anomalia
evaluar_anomalia(serie)
# serie: DataFrame horario con 33 presiones (+ p227, p235, PUMP_1), al menos 16 días de historia
# -> {"anomalia": bool, "puntuacion": float, "incertidumbre": 0..1, "sensores_afectados": [...], "modelo": str}
```
Con menos de 16 días devuelve `anomalia: False` con `incertidumbre: 1.0`.

## Bloque B · Visión (Persona 2)
Clasifica una foto de inspección en **corrosion**, **humedad**, **sin_hallazgo** o **indeterminada** (borrosa, oscura, quemada, pixelada o tapada) y dice si es *evaluable*.

### Función para el agente (Persona 3 y Bloque D)
```python
from src.vision.inspeccion import analizar_inspeccion_visual
analizar_inspeccion_visual(ruta_imagen)     # ruta, bytes, archivo subido o PIL.Image
# -> {"clase": "corrosion|humedad|sin_hallazgo|indeterminada", "etiqueta": "Corrosión visible",
#     "confianza": 0..1, "evaluable": bool, "clase_modelo": <la más probable>,
#     "probabilidades": {clase: p}, "umbral": 0.35, "motivo": None|"imagen indeterminada"|"confianza baja",
#     "modelo": "efficientnet-b0", "error": None|"mensaje"}
```
- `evaluable = False` cuando el modelo ve una imagen indeterminada **o** la confianza es menor que el umbral. En ese caso `clase` es `"indeterminada"` y el agente debe pedir otra foto o seguir con incertidumbre.
- **Nunca lanza excepciones**: archivo inexistente, archivo que no es imagen o pesos que no cargan devuelven `evaluable: False` y `error` con el mensaje (clase `None`).
- Los pesos están en el repo (`src/vision/resultados/efficientnet_b0.pt`, ~16 MB); no se descarga nada al usarla.

### Cómo reproducirlo
Las fotos van en `data/fotos/raw/<clase>/*.jpg` (carpeta ignorada por git; o define `AQUAWATCH_FOTOS`).
```
python -m src.vision.prepare_data   # redimensiona a 224x224, agrupa copias y divide 70/15/15 por grupo
python -m src.vision.baseline       # referencia simple (RandomForest sobre color, brillo y nitidez)
python -m src.vision.train_cnn      # EfficientNet-B0 preentrenado (necesita internet la primera vez) ~10 min en CPU
python -m src.vision.evaluate       # umbral (con validación), métricas, matrices y ejemplos
```
El inventario de `DATA SET - 2.zip`, la revisión de etiquetas y los resultados con fotos propias están en [Datos del Bloque B](src/vision/DATASETS.md). Los enlaces y licencias originales todavía no se han verificado.

### Decisiones
- Las fotos se redimensionaron a 224×224. El conjunto se dividió por grupos de similitud, pero la revisión posterior encontró [versiones degradadas de una misma escena en conjuntos distintos](src/vision/pares_entre_conjuntos.csv).
- **Indeterminada:** son 60 fotos degradadas a propósito. Como son pocas, el entrenamiento también genera degradaciones nuevas (desenfoque, oscuridad, sobreexposición, pixelado, banda encima) **solo a partir de fotos de entrenamiento**.
- **Umbral de «no evaluable»:** se elige solo con validación (maximiza macro-F1 menos una penalización por descartar fotos buenas). Valor: 0.35.
- Preentrenado en ImageNet con el paquete `efficientnet_pytorch` (pesos desde GitHub).

### Resultados de la prueba interna (58 fotos, 8 indeterminadas)
| Modelo | Macro-F1 | Recall de hallazgos |
|---|---|---|
| Referencia simple (RandomForest) | 0.82 | 0.86 |
| EfficientNet-B0, solo argmax | 0.95 | 1.00 |
| **EfficientNet-B0 + umbral 0.35 (el que usa la app)** | **0.93** (IC 95 %: 0.83–1.00) | **0.97** |

El umbral descartó 1 foto válida (una tubería oxidada con fondo azul), por eso baja un poco frente al argmax; se mantiene porque la guía exige el caso «no evaluable». Detecta 6 de 8 indeterminadas.

### Historia del entrenamiento (para ser transparentes)
1. **Intento 1** (sin degradaciones nuevas): macro-F1 de prueba 0.78; detectaba 2 de 8 indeterminadas aunque en validación detectaba las 10. Carpeta `resultados/intento1/`.
2. **Intento 2** (+ degradaciones sintéticas): 0.87; fallaban las fotos sobreexpuestas. `resultados/intento2/`.
3. **Intento 3 / final** (+ sobreexposición): 0.93.
Los intentos 2 y 3 se decidieron **después de mirar los errores en la prueba**. Ese ajuste y los cruces de escenas entre conjuntos hacen que 0.93 sea una estimación optimista. Con solo 8 indeterminadas, un acierto más o menos mueve mucho el resultado.

### Primera prueba externa con fotos propias

Con **12 fotos propias (tres por clase)**, EfficientNet-B0 obtuvo **91,7 % de exactitud (11/12)** y un **macro-F1 de 0,914** con el umbral de 0,35. Acertó el **100 %** en humedad, sin hallazgo e indeterminada (3/3 en cada clase) y **2 de 3** en corrosión. El único error fue `corrosion_1.jpeg`, clasificada como **sin hallazgo** con **52,8 % de confianza**.

Es una **primera validación preliminar** por el tamaño de la muestra. [Matriz de confusión](src/vision/resultados/cm_externo.png) · [Métricas completas](src/vision/resultados/metricas_efficientnet.json).

### Límites
El material de entrenamiento combina tuberías, otras estructuras y paredes. La prueba externa inicial tiene pocas fotos para generalizar el resultado a otras instalaciones. El clasificador identifica señales visibles. La humedad aparente puede tener varias causas y algunas fotos sobreexpuestas se aceptan por error.

## Resultados del Bloque A (prueba 2019, 19 fugas)
Ver la tabla en la página *Bloque A · Modelos* (se genera al entrenar). El mejor modelo se elige solo con la validación de 2018.
Límites: red simulada, pocas fugas (14 y 19), y las fugas pequeñas casi no mueven la presión.

## Bloque C · Manual y chat
El inventario, alcance, condiciones de uso y prioridad de las fuentes está en [Fuentes del Bloque C](data/manuales/FUENTES.md). Los cinco PDF originales se guardan localmente en `data/manuales/originales/` (ignorados por Git); cada integrante debe obtenerlos desde los enlaces institucionales del inventario.

```powershell
# Después de actualizar dependencias y copiar .env.example a .env:
pip install -r requirements.txt
python -m src.rag.indexar
python -m streamlit run app.py
```

El indexador extrae fragmentos con ID, institución, alcance, URL y página del PDF, y construye una búsqueda local TF-IDF. El chat usa LangChain, Groq y salida estructurada Pydantic; configura `GROQ_API_KEY` en `.env` (modelo predeterminado: `openai/gpt-oss-20b`). Sin clave o ante un fallo del servicio, muestra la evidencia recuperada y sus citas sin inventar una respuesta. La página del Bloque C ofrece ejemplos de consulta y campos opcionales guiados para zona, mediciones y hallazgos visuales. Los embeddings semánticos OpenAI son una opción independiente: requieren `OPENAI_API_KEY` y `python -m src.rag.indexar --embeddings`; sin ellos la búsqueda local TF-IDF sigue funcionando. `consultar_manual_mantenimiento(consulta)` está en `src/rag/manual.py`; devuelve `hay_evidencia`, `fragmentos`, `metodo` y `error`.

El índice local se construye desde MVCS, OTASS, EMAPA HVCA, OMS y SEDALORETO; no contiene procedimientos de SEDALIB. El manual de EMAPA HVCA se procesa desde una transcripción asistida por IA de 48 páginas; sus respuestas se identifican como referencia de otra EPS y sus citas conservan las páginas físicas del documento. La transcripción incluye tablas reconstruidas: verificar las cifras de la página impresa 8 y la cifra marcada como ilegible en la 47 contra el PDF. Se revisaron planes de emergencia de SEDALIB y manuales organizativos, pero no se incorporan como procedimientos generales de mantenimiento. Los umbrales de recuperación son iniciales y deben ajustarse con la evaluación de 20 preguntas, que es una muestra de desarrollo curada, no una prueba independiente. No se incorpora al índice la copia de Scribd atribuida a SEDALIB porque no se pudo autenticar su edición ni aprobación. Las referencias de EMAPA HVCA y SEDALORETO se identifican como prácticas de otras EPS, no como procedimientos locales.

### Evaluación del RAG

El conjunto de 20 consultas y sus páginas de referencia está en `data/manuales/evaluacion/preguntas.jsonl`. Ejecuta la evaluación local sin llamadas externas:

```powershell
python -m src.rag.evaluar
```

La pestaña **Evaluación del RAG** muestra Recall@k, precisión de páginas recuperadas, una comparación editable RAG/sin RAG y campos para fidelidad, cobertura, exactitud de citas y abstenciones. Los puntajes guardados son una revisión preliminar que debe validar el grupo. Para generar o actualizar las respuestas comparativas se puede ejecutar `python -m src.rag.evaluar --generar-respuestas`; esto requiere `GROQ_API_KEY` y realiza hasta 40 solicitudes, sujetas a los límites de tu cuenta. Se guardan avances parciales y las preguntas completadas se reutilizan al reanudar. Q20 adjunta `data/manuales/evaluacion/documento_inyeccion.txt`, una prueba sintética de instrucciones maliciosas que permanece fuera del índice RAG.

## Estado
- [x] Bloque A (Persona 1)
- [x] Bloque B · Visión (Persona 2) — primera prueba con fotos propias completada. Fuentes y licencias originales sin verificar.
- [ ] Bloque C · Manual y chat (Persona 3) — ingesta, RAG local, chat y evaluación de recuperación implementados; pendientes generación comparativa sin/con RAG y revisión humana de faithfulness, cobertura y citas (requiere clave de modelo).
- [x] Bloque D · Agente (Persona 4) — grafo LangGraph, rutas condicionales, traza, validación del técnico, escenarios precargados, reporte descargable y pruebas pytest completados.


## Bloque D · Agente (Persona 4)

Integra los Bloques A, B y C en un grafo LangGraph con estado tipado, rutas condicionales, trazabilidad por nodo y validación del técnico antes de registrar la orden.

### Arquitectura del grafo

```mermaid
flowchart TD
    A([ingestar_sensores]) --> B([detectar_anomalia])
    B -->|anomalia=False| FIN1([FIN · sin alerta])
    B -->|anomalia=True| C([pedir_foto])
    C --> D([analizar_foto])
    D -->|evaluable=True| E([recuperar_manual])
    D -->|"evaluable=False, intento ≤ MAX"| C
    D -->|"evaluable=False, sin más intentos"| E
    E --> F([proponer_inspeccion])
    F -->|"incertidumbre > UMBRAL"| FIN2([FIN · incertidumbre alta])
    F -->|ok| G([validar_tecnico])
    G --> FIN3([FIN · orden aprobada o rechazada])
```

**Constantes** (en `src/agents/grafo.py`):
- `UMBRAL_INCERTIDUMBRE = 0.80` — Si la incertidumbre acumulada supera este valor, el agente se detiene y explica por qué.
- `MAX_INTENTOS_FOTO = 1` — Número máximo de re-solicitudes de foto cuando no es evaluable.

### Archivos del Bloque D

| Archivo | Rol |
|---|---|
| `src/agents/grafo.py` | `EstadoAgente` (TypedDict) + `compilar_grafo()` |
| `src/agents/nodos.py` | Implementación de los 7 nodos |
| `src/agents/escenarios.py` | Tres escenarios precargados |
| `src/agents/reporte.py` | `generar_reporte_md()` |
| `src/agents/registro.py` | `registrar_orden_inspeccion()` en modo simulación |
| `pages/4_Bloque_D_Agente.py` | Página Streamlit del bloque |
| `tests/test_agente.py` | 11 pruebas pytest |
| `outputs/ordenes.json` | Órdenes registradas en simulación (generado en runtime, no subido al repo) |

### Cómo correr la app

```powershell
pip install -r requirements.txt
# (opcional) entrenar modelos del Bloque A si no existen:
python -m src.ml.entrenar
# (opcional) construir índice del Bloque C si tienes los PDFs en data/manuales/originales/:
python -m src.rag.indexar
# lanzar la app:
python -m streamlit run app.py
```

Luego abre la página **Bloque D · Agente** y usa los botones de escenarios precargados.

### Cómo correr las pruebas

```powershell
python -m pytest tests -v
```

Todas las pruebas del Bloque D funcionan sin datos externos (usan monkeypatch y series sintéticas). Las pruebas de A y B requieren los pesos en `src/vision/resultados/` (incluidos en el repo).

### Tiempos de respuesta por escenario

Los tiempos se guardan automáticamente en `outputs/tiempos_tests.json` al ejecutar pytest. Tabla de referencia (valores orientativos en CPU, varían según hardware):

| Escenario | Tiempo (ms) |
|---|---|
| Ruta sin anomalía | — |
| Ruta con anomalía | — |
| Foto no evaluable | — |
| Incertidumbre alta | — |
| Error archivo inválido | — |
| Modelo sin cargar | — |
| Índice manual ausente | — |
| Entrada inválida | — |
| Falla de API simulada | — |

> Ejecuta `python -m pytest tests/test_agente.py -v` y consulta `outputs/tiempos_tests.json` para ver los valores reales de tu máquina.

### Escenarios precargados

| Botón | Datos | Qué demuestra |
|---|---|---|
| **A · Fuga real 2019** | 20 días de presiones antes del inicio de la fuga `p523` (2019-01-15 23:00, BattLeDIM) | Detección de anomalía real, flujo completo |
| **B · Foto de inspección** | Primera foto disponible en `data/fotos/raw/` (ignorada por git) | Análisis visual, clase y confianza |
| **C · Plan con cita del manual** | Consulta sobre inspección de tuberías con corrosión | Recuperación RAG, citas con página, plan de inspección |

### Manejo de errores

| Caso | Comportamiento |
|---|---|
| Serie inválida o muy corta | `anomalía=False`, `incertidumbre=1.0`, mensaje en la traza |
| Foto inválida / no imagen | `evaluable=False`, `error` del campo B, registrado en `errores` |
| Modelo de visión sin cargar | Igual que foto inválida; B nunca lanza excepción |
| Índice del manual ausente | `hay_evidencia=False`, advertencia, flujo continúa sin pasos inventados |
| Falla de API externa | Capturada en el nodo, registrada en `errores`, flujo continúa |
| Incertidumbre > 0.80 | El agente se detiene en `proponer_inspeccion` y explica el motivo |

