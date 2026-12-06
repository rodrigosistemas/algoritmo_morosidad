"""Evaluación final con el 20 % de prueba (una sola vez) y traducción del puntaje a categoría SBS.

Los modelos y umbrales vienen congelados del notebook 04: aquí no se entrena ni se elige nada.
Las predicciones de la prueba se guardan y recién después se crea el candado `prueba_ejecutada.lock`.
Si el candado existe, solo se releen las predicciones guardadas.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

import config as cfg
import modelos as mo

ID, Y = cfg.ID_SOLICITUD, cfg.OBJETIVO
NOMBRE_MOSTRAR = {"Perdida": "Pérdida"}
ORDEN = tuple(NOMBRE_MOSTRAR.get(nombre, nombre) for nombre, _ in cfg.TRAMOS_SBS_CONSUMO)   # Normal ... Pérdida


# ============================================================ Prueba: puntuación única
def ruta_prediccion(escenario: str):
    return cfg.ARTEFACTOS / f"pred_prueba_{escenario}.csv"


def matriz_prueba(app_test, crudas, construidas, paquete: dict) -> pd.DataFrame:
    """Variables de la prueba con las mismas columnas, orden y categorías que el entrenamiento."""
    cols = list(paquete["columnas"])
    X = mo.matriz_columnas(mo.preparar_aplicacion(app_test).reset_index(drop=True), crudas, construidas, cols)
    return mo.alinear_categorias(X[cols], paquete["niveles"])


def puntuar_prueba_una_vez(app_test, crudas, construidas, split, log=print) -> dict:
    """Puntaje de la prueba por escenario (SK_ID_CURR, TARGET, score). La primera vez puntúa y crea el candado."""
    cfg.crear_carpetas()
    esperados = set(split.loc[split["particion"] == "prueba", ID])
    if set(app_test[ID]) != esperados:
        raise ValueError("app_test debe contener exactamente las solicitudes de la partición de prueba.")

    if cfg.CANDADO_PRUEBA.exists():
        faltan = [e for e in cfg.ESCENARIOS if not ruta_prediccion(e).exists()]
        if faltan:
            raise RuntimeError(f"El candado existe pero faltan las predicciones de {faltan}. No se puede volver a puntuar.")
        log("La prueba ya se evaluó (candado presente): se leen las predicciones guardadas.")
        return {e: pd.read_csv(ruta_prediccion(e), dtype={ID: "int64"}) for e in cfg.ESCENARIOS}

    huella_actual = mo.huella_particion(split)
    salida, huellas = {}, {}
    for e in cfg.ESCENARIOS:
        paquete, reg = mo.cargar_congelado(e)
        if reg["huella_particion"] != huella_actual:
            raise ValueError("La partición cambió desde que se congelaron los modelos: no se evalúa.")
        X = matriz_prueba(app_test, crudas, construidas, paquete)
        ids = mo.preparar_aplicacion(app_test).reset_index(drop=True)[ID].to_numpy()
        y = app_test.set_index(ID).loc[ids, Y].to_numpy().astype(int)
        salida[e] = pd.DataFrame({ID: ids, Y: y, "score": paquete["modelo"].predict_proba(X)[:, 1]})
        huellas[e] = reg["huella_particion"]
    for e, d in salida.items():          # primero las predicciones, al final el candado
        d.to_csv(ruta_prediccion(e), index=False)
    cfg.CANDADO_PRUEBA.write_text(json.dumps({"fecha": datetime.now().isoformat(timespec="seconds"),
                                              "huella_particion": huellas, "n_prueba": int(len(esperados))}, indent=1), encoding="utf-8")
    log(f"Prueba puntuada y candado creado: {cfg.CANDADO_PRUEBA.name}")
    return salida


def comparar_con_oof(metricas_oof: dict, metricas_prueba: dict) -> pd.DataFrame:
    """Prueba menos OOF en las métricas comunes: si son parecidas, el modelo no memorizó."""
    return pd.DataFrame([{"metrica": m, "oof": metricas_oof[m], "prueba": metricas_prueba[m],
                          "diferencia": metricas_prueba[m] - metricas_oof[m]}
                         for m in ("auc", "ks", "pr_auc", "recall", "precision", "tasa_alerta")])


# ============================================================ Categoría SBS del puntaje
# Normal: puntaje bajo el umbral. Los alertados se reparten en CPP, Deficiente, Dudoso y Pérdida por cuartiles
# del puntaje OOF de entrenamiento. Es una categoría relativa: usa los nombres de la norma, no sus días de atraso.
def cortes_por_categoria(score_oof, umbral: float) -> list[float]:
    """Cuatro cortes crecientes: el umbral y los cuartiles del puntaje de los alertados."""
    s = np.asarray(score_oof, dtype=float)
    alertados = s[s >= umbral]
    if len(alertados) < 40:
        raise ValueError("Muy pocos alertados para repartirlos en cuatro categorías.")
    cortes = [float(umbral), *[float(q) for q in np.quantile(alertados, [0.25, 0.50, 0.75])]]
    if not all(a < b for a, b in zip(cortes, cortes[1:])):
        raise ValueError("Los cortes de categoría no son estrictamente crecientes.")
    return cortes


def asignar_categoria(score, cortes) -> pd.Series:
    """Categoría ordenada (Normal < CPP < Deficiente < Dudoso < Pérdida) de cada puntaje."""
    idx = np.searchsorted(np.asarray(cortes, dtype=float), np.asarray(score, dtype=float), side="right")
    return pd.Series(pd.Categorical.from_codes(idx, categories=list(ORDEN), ordered=True), name="categoria")


def wilson(k, n, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson al 95 % para una proporción (sirve bien con tasas pequeñas)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / d
    mitad = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (float(centro - mitad), float(centro + mitad))


def tabla_categorias(y, categoria: pd.Series) -> pd.DataFrame:
    """Por categoría: solicitantes, morosos, tasa de mora con su intervalo y % de morosos capturados."""
    y = np.asarray(y).astype(int)
    cat = pd.Series(categoria).reset_index(drop=True)
    total, morosos = len(y), int(y.sum())
    filas = []
    for c in ORDEN:
        m = (cat == c).to_numpy()
        n, k = int(m.sum()), int(y[m].sum())
        lo, hi = wilson(k, n)
        filas.append({"categoria": c, "n": n, "pct_solicitantes": n / total, "morosos": k,
                      "tasa_mora": k / n if n else float("nan"), "ic_inf": lo, "ic_sup": hi,
                      "veces_tasa_total": (k / n) / (morosos / total) if n else float("nan"),
                      "pct_morosos_capturados": k / morosos})
    return pd.DataFrame(filas)


def es_creciente(tasas) -> bool:
    """True si la tasa de mora no baja al pasar a una categoría más severa."""
    return bool(np.all(np.diff(np.asarray(tasas, dtype=float)) >= 0))
