# AquaWatch AI · Grupo 05 · Sistemas Inteligentes (UNT 2026-II)

Detecta anomalías en una red de agua con sensores, revisa fotos de inspección y propone qué inspeccionar, con validación de una persona. Todo se entrega en **Streamlit**.

## Cómo correr la app
```
pip install -r requirements.txt
python -m src.ml.entrenar        # entrena y guarda src/ml/resultados/ (tarda unos minutos)
python -m streamlit run app.py
```
Pruebas: `python -m pytest tests`

## Carpetas
| Carpeta | Contenido |
|---|---|
| `app.py`, `Inicio.py`, `pages/` | Aplicación: Inicio y Bloques A, B, C, D |
| `src/ml` | Bloque A (Persona 1): datos, modelos, `evaluar_anomalia` |
| `src/vision`, `src/rag`, `src/agents` | Bloques B, C, D (vacíos por ahora) |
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

## Resultados del Bloque A (prueba 2019, 19 fugas)
Ver la tabla en la página *Bloque A · Modelos* (se genera al entrenar). El mejor modelo se elige solo con la validación de 2018.
Límites: red simulada, pocas fugas (14 y 19), y las fugas pequeñas casi no mueven la presión.

## Estado
- [x] Bloque A (Persona 1)
- [ ] Bloque B · Visión (Persona 2)
- [ ] Bloque C · Manual y chat (Persona 3)
- [ ] Bloque D · Agente (Persona 4)
