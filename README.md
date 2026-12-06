# Algoritmo predictivo de morosidad alineado con la normativa SBS

Pipeline en Python que predice el impago con el dataset Home Credit Default Risk. Compara dos escenarios:
**A** (con historial de pagos y buró) y **B** (solo los datos de la solicitud, como una inmobiliaria).

## Cómo ejecutarlo

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Copia los 8 CSV en `datos_crudos/` (ver `datos_crudos/LEEME.md`).
2. Ejecuta los notebooks de `notebooks/` en orden (01 a 05).
3. Para comprobar las reglas del código: `py -m pytest tests -q`

## Qué hace cada notebook

| Notebook | Qué hace | Salidas |
|---|---|---|
| 01_datos_y_eda | Lee los datos, separa 80 % entrenamiento y 20 % prueba, describe los datos | T00, T02, T02b, T03, F4-1, F4-2, F4-3 |
| 02_variables | Construye las 23 variables de la normativa y arma los escenarios A y B | T07, T08, T09 |
| 03_modelado | Mide cuánto aportan las variables construidas y compara 4 modelos | T14, T15, T19, T20, F5-3, F5-6 |
| 04_seleccion_y_umbral | Elige el mejor modelo, lo afina, fija el umbral y lo congela | T23 |
| 05_prueba_y_categoria_sbs | Evalúa **una sola vez** con el 20 % de prueba y traduce el puntaje a categoría SBS | T27, T28, T31, T32, F5-12, F5-16 |

Las tablas y figuras quedan en `resultados/`. Los modelos congelados y las predicciones, en `artefactos/`.

## Código (`codigo/`)

| Módulo | Contenido |
|---|---|
| `config.py` | Semilla, folds, parámetros de los modelos, rutas |
| `datos.py` | Lectura de los CSV, partición 80/20 con folds, descripción de los datos |
| `variables.py` | Las 23 variables construidas y los escenarios |
| `metricas.py` | AUC, KS, recall, precisión, umbral y matriz de confusión |
| `modelos.py` | Los 4 modelos, ablación, comparación, afinado y congelado |
| `evaluacion.py` | Evaluación con la prueba (con candado) y categoría SBS |
| `graficos.py` | Figuras y tablas de salida con la paleta SBS |

## Reglas del diseño

- Solo se usan registros anteriores a la solicitud, para no filtrar información del futuro.
- El 20 % de prueba se evalúa una sola vez. Al terminar se crea `artefactos/prueba_ejecutada.lock` y ya no se puede volver a puntuar.
- No se rebalancean las clases: el desbalance (8,07 % de morosos) se maneja con el umbral (recall mínimo 0,70).
- `CODE_GENDER` no entra a ningún modelo.
