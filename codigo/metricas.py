"""Métricas de clasificación, elección del umbral y matriz de confusión."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

ETIQUETAS_REAL = ["Real: no moroso (0)", "Real: moroso (1)"]
ETIQUETAS_PRED = ["Predicho: no moroso (0)", "Predicho: moroso (1)"]


def fmt(n) -> str:
    """Miles con coma: 307511 -> '307,511'."""
    return f"{n:,.0f}"


def ks_estadistico(y_true, y_score) -> float:
    """KS: la mayor distancia entre la tasa de morosos detectados y la de buenos marcados por error."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def metricas(y_true, y_score, umbral: float | None = None) -> dict:
    """AUC, Gini, KS y PR-AUC; si se da `umbral`, también las métricas de clasificación en ese umbral."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    auc = roc_auc_score(y_true, y_score)
    salida = {"auc": float(auc), "gini": float(2 * auc - 1), "ks": ks_estadistico(y_true, y_score),
              "pr_auc": float(average_precision_score(y_true, y_score))}
    if umbral is not None:
        salida.update(metricas_umbral(y_true, y_score, umbral))
    return salida


def metricas_umbral(y_true, y_score, umbral: float) -> dict:
    """Recall, precisión, F1, especificidad y tasa de alerta si se marca como moroso todo puntaje >= umbral."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_score, dtype=float) >= umbral).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    recall = vp / (vp + fn) if (vp + fn) else 0.0
    precision = vp / (vp + fp) if (vp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    especificidad = vn / (vn + fp) if (vn + fp) else 0.0
    return {"umbral": float(umbral), "recall": float(recall), "precision": float(precision), "f1": float(f1),
            "especificidad": float(especificidad), "tasa_alerta": float((vp + fp) / len(y_true)),
            "vp": int(vp), "fp": int(fp), "fn": int(fn), "vn": int(vn)}


def recall_a_tasa_alerta(y_true, y_score, tasa_alerta: float) -> float:
    """Recall que se logra al marcar la fracción `tasa_alerta` de solicitudes con mayor puntaje."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    if not 0 < tasa_alerta <= 1:
        raise ValueError("tasa_alerta debe estar en (0, 1].")
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(round(tasa_alerta * len(y))))
    orden = np.argsort(-s, kind="mergesort")           # estable: los empates conservan el orden original
    return float(y[orden[:k]].sum() / y.sum())


def elegir_umbral(y_true, y_score, recall_objetivo: float) -> float:
    """Mayor umbral que alcanza el recall objetivo (es el que genera menos falsos positivos)."""
    if not 0 < recall_objetivo <= 1:
        raise ValueError("recall_objetivo debe estar en (0, 1].")
    y_true = np.asarray(y_true).astype(int)
    # drop_intermediate=False: así no se omite ningún umbral posible
    fpr, tpr, umbrales = roc_curve(y_true, np.asarray(y_score, dtype=float), drop_intermediate=False)
    idx = int(np.argmax(tpr >= recall_objetivo))
    if tpr[idx] < recall_objetivo:
        idx = len(tpr) - 1
    umbral = float(umbrales[idx])
    if not np.isfinite(umbral):                        # el primer umbral de roc_curve puede ser infinito
        umbral = float(np.nextafter(np.max(y_score), np.inf))
    return umbral


def matriz_confusion(y_true, y_score, umbral: float) -> dict:
    """Matriz 2x2: filas = real, columnas = predicho, positivo = moroso. Con conteos y % de cada fila."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_score, dtype=float) >= umbral).astype(int)
    conteos = pd.DataFrame(confusion_matrix(y_true, pred, labels=[0, 1]), index=ETIQUETAS_REAL, columns=ETIQUETAS_PRED)
    pct_fila = conteos.div(conteos.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return {"conteos": conteos, "pct_fila": pct_fila, "umbral": float(umbral), "n": int(len(y_true))}
