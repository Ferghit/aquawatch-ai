# Datos del Bloque B

El modelo se entrenó con `DATA SET - 2.zip`, el archivo de trabajo entregado al equipo. Contiene 407 JPEG que coinciden, por ruta y dimensiones, con el [manifiesto del modelo](resultados/manifest.csv). Las fotos muestran señales visuales generales de óxido, corrosión y humedad. Incluyen tuberías, pero también estructuras metálicas y paredes de interiores. Sirven para entrenar el clasificador de apariencias. El equipo realizó además una primera prueba externa con fotos propias.

## Inventario y procedencia

| Clase | Fotos | Dimensiones originales | Contenido observado | Procedencia y licencia |
|---|---:|---|---|---|
| `corrosion` | 120 | 360 × 360 | Óxido o deterioro aparente en metal, incluidas tuberías, uniones, tanques y estructuras | La guía menciona Roboflow Universe. Proyecto, versión, autor y licencia sin verificar. Hay marcas de Alamy y Shutterstock en fotos concretas. |
| `humedad` | 120 | 640 × 640 | Manchas compatibles con humedad o moho en paredes, techos y ventanas | La guía menciona Roboflow Universe. Proyecto, versión, autor y licencia sin verificar. |
| `sin_hallazgo` | 107 | 640 × 640 | Archivos `tuberia_sana_*.jpg`, principalmente tuberías sin defecto aparente. No hay un lote separado de paredes limpias. | La guía menciona Roboflow Universe. Proyecto, versión, autor y licencia sin verificar. Hay marcas de Dreamstime, Shutterstock e iStock en fotos concretas. |
| `indeterminada` | 60 | 224 × 224 | Fotos del material de trabajo degradadas con desenfoque, oscuridad, sobreexposición, pixelado u obstrucciones | Transformaciones de fotos previas. La licencia de las imágenes de partida sigue sin verificar. |

El ZIP solo trae los JPEG por clase. No incluye enlaces, archivos de licencia, README de exportación ni anotaciones de detección. Los JPEG conservan metadatos JFIF, sin EXIF ni XMP de atribución. Por lo tanto, tampoco se pudo confirmar si los datasets originales traían cajas de detección. La mención de Roboflow en la guía y en el campo `origen` del manifiesto documenta lo que se reportó al preparar los datos. La plataforma indica que la licencia se consulta en la página de cada proyecto. [Guía oficial de Roboflow Universe](https://docs.roboflow.com/datasets/universe/universe/download-a-universe-dataset).

Como pistas para recuperar las fuentes, `corrosion_003.jpg` y `corrosion_049.jpg` llevan marca de Alamy, y `corrosion_118.jpg` muestra Shutterstock y el identificador 281268587. En `sin_hallazgo`, `tuberia_sana_006.jpg` muestra Dreamstime, `tuberia_sana_018.jpg` muestra Shutterstock y `tuberia_sana_061.jpg` muestra iStock. Esas marcas ayudan a rastrear imágenes individuales. La atribución y las condiciones de uso requieren el enlace de la versión original o la documentación de su exportación.

## Revisión visual de las etiquetas

Se inspeccionaron las 407 imágenes en hojas de contacto y se ampliaron los casos dudosos. Se buscaron óxido visible en metal, manchas compatibles con humedad, superficies sin señales claras y defectos de imagen que impiden evaluarla. [La revisión visual](revision_visual.csv) registra los casos ambiguos o alejados del objetivo de tuberías. La columna `accion_propuesta` sirve para armar una futura versión curada. Las etiquetas y particiones del modelo entregado se conservan para poder reproducir sus resultados.

El archivo [`revisar_etiquetas.csv`](resultados/revisar_etiquetas.csv) sigue siendo la salida del modelo para discrepancias con confianza superior al 85 %. Está vacío. La revisión visual usa el contenido de las fotos y puede detectar casos que ese filtro pasa por alto.

## Reproducción y límites de la prueba interna

Las fotos se restauraron en `data/fotos/raw/<clase>/` y se prepararon a 224 × 224 en `data/fotos/processed/<clase>/` usando las rutas y la división del manifiesto. Ambas carpetas están ignoradas por Git. La evaluación local reprodujo el umbral 0,35, las predicciones de las 58 fotos de prueba y el macro-F1 de 0,9276.

La división agrupó fotos por similitud y no hay archivos idénticos byte por byte. La revisión detectó [variantes degradadas de una misma escena en conjuntos distintos](pares_entre_conjuntos.csv). Por ejemplo, `indeterminada_007.jpg` e `indeterminada_043.jpg` están en prueba, y sus contrapartes claras, `humedad_060.jpg` y `humedad_034.jpg`, están en entrenamiento. La división por similitud se debe completar con el vínculo entre cada original y sus variantes al crear una nueva versión de los datos. El 0,9276 queda como resultado interno histórico, afectado por estos cruces y por las iteraciones hechas tras observar los errores de prueba.

## Prueba externa con fotos propias

La primera prueba externa se realizó con **12 fotos propias, tres por clase**, usando el umbral de 0,35. El modelo obtuvo **91,7 % de exactitud (11/12)** y un **macro-F1 de 0,914**.

| Clase real | Aciertos | Proporción |
|---|---:|---:|
| Corrosión | 2/3 | 66,7 % |
| Humedad | 3/3 | 100 % |
| Sin hallazgo | 3/3 | 100 % |
| Indeterminada | 3/3 | 100 % |

El único error fue `corrosion_1.jpeg`, clasificada como **sin hallazgo** con **52,8 % de confianza**. Es una **primera validación preliminar**. Con solo tres fotos por clase, hace falta ampliar el conjunto con más escenas de inspección para estimar el desempeño con mayor precisión. [Métricas completas](resultados/metricas_efficientnet.json) · [Matriz de confusión](resultados/cm_externo.png).

Las fotos se guardan en `data/fotos/test_externo/<clase>/`. Para reproducir la prueba o ampliarla, usar fotos de escenas distintas, etiquetarlas antes de mirar la predicción y ejecutar `python -m src.vision.evaluate` con el entorno virtual activo.
