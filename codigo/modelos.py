"""Modelado con el 80 % de entrenamiento: matriz de variables, 4 modelos, ablación, comparación, afinado y congelado.

La prueba (20 %) no se toca aquí. Cada configuración se guarda al terminar, para poder reanudar si se corta la corrida.
"""
from __future__ import annotations

import hashlib
import json
import time
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config as cfg
import datos as da
import metricas as me
import variables as va

ID, Y = cfg.ID_SOLICITUD, cfg.OBJETIVO
SENTINELA_DAYS_EMPLOYED = 365243
METRICAS = ("auc", "ks", "pr_auc", "recall_alerta")


# ============================================================ Matriz de variables por escenario
def preparar_aplicacion(app: pd.DataFrame) -> pd.DataFrame:
    """Limpieza fija que no mira TARGET: el valor 365243 de DAYS_EMPLOYED pasa a nulo."""
    app = app.copy()
    if "DAYS_EMPLOYED" in app.columns:
        app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].replace(SENTINELA_DAYS_EMPLOYED, np.nan)
    return app


def a_categoricas(X: pd.DataFrame) -> pd.DataFrame:
    """Las columnas de texto pasan a category, con las mismas categorías en todos los folds."""
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            X[c] = pd.Categorical(X[c].astype("object"))
    return X


def matriz_columnas(app: pd.DataFrame, crudas: pd.DataFrame, construidas: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Matriz con exactamente las columnas pedidas (de application, agregados crudos o construidas), en ese orden."""
    cols = list(cols)
    if len(cols) != len(set(cols)):
        raise ValueError("Columnas repetidas en el escenario.")
    ids = app[ID].to_numpy()
    partes = []
    for fuente, reindexar in ((app, False), (crudas, True), (construidas, True)):
        c = [x for x in cols if x in fuente.columns]
        if c:
            partes.append((fuente.reindex(ids) if reindexar else fuente)[c].reset_index(drop=True))
    X = pd.concat(partes, axis=1)
    faltan = [c for c in cols if c not in X.columns]
    if faltan:
        raise KeyError(f"Columnas del escenario que no se encontraron: {faltan[:5]}")
    return a_categoricas(X[cols])


def matriz_escenario(app, crudas, construidas, esc: dict, escenario: str, con_sbs: bool) -> pd.DataFrame:
    """Base (con_sbs=False) o Base + variables construidas (con_sbs=True) de un escenario."""
    cols = list(esc[escenario]["base"]) + (list(esc[escenario]["sbs"]) if con_sbs else [])
    return matriz_columnas(app, crudas, construidas, cols)


def preparar_entrenamiento(app_train: pd.DataFrame, split: pd.DataFrame):
    """Devuelve (app lista, y, folds) y comprueba que solo hay solicitudes de entrenamiento."""
    app_train = preparar_aplicacion(app_train).reset_index(drop=True)
    if (split.set_index(ID).reindex(app_train[ID])["particion"] != "entrenamiento").any():
        raise ValueError("app_train contiene solicitudes que no son de la partición de entrenamiento.")
    return app_train, app_train[Y].to_numpy().astype(int), da.indices_folds(split, app_train[ID].to_numpy())


# ============================================================ Los 4 modelos
class Winsorizador(BaseEstimator, TransformerMixin):
    """Recorta cada columna a los percentiles que aprendió con el fold de entrenamiento."""

    def __init__(self, inferior: float = 0.01, superior: float = 0.99):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.lim_inf_ = np.nanquantile(X, self.inferior, axis=0)
        self.lim_sup_ = np.nanquantile(X, self.superior, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.lim_inf_, self.lim_sup_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def modelo_regresion_logistica(params: dict | None = None) -> Pipeline:
    """Regresión logística: numéricas con mediana, indicador de nulos, winsorización y escalado; categóricas one-hot."""
    numericas = make_column_selector(dtype_include=np.number)
    categoricas = make_column_selector(dtype_include="category")
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("winsor", Winsorizador(cfg.WINSOR_INFERIOR, cfg.WINSOR_SUPERIOR)),
            ("escalar", StandardScaler()),
        ]), numericas),
        ("nulos", MissingIndicator(features="missing-only", error_on_new=False), numericas),
        ("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="Sin dato")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)),
        ]), categoricas),
    ], remainder="drop")
    return Pipeline([("pre", pre), ("lr", LogisticRegression(**{**cfg.PARAMS_REG_LOGISTICA, **(params or {})}))])


def modelo_random_forest(params: dict | None = None) -> Pipeline:
    """Random Forest: maneja nulos por sí mismo; las categorías pasan a códigos."""
    from sklearn.ensemble import RandomForestClassifier
    pre = ColumnTransformer([
        ("num", "passthrough", make_column_selector(dtype_exclude="category")),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
         make_column_selector(dtype_include="category")),
    ], remainder="drop")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(**{**cfg.PARAMS_RANDOM_FOREST, **(params or {})}))])


def modelo_xgboost(params: dict | None = None):
    from xgboost import XGBClassifier
    return XGBClassifier(**{**cfg.PARAMS_XGBOOST, **(params or {})})


def modelo_lightgbm(params: dict | None = None):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**{**cfg.PARAMS_LIGHTGBM, **(params or {})})


FABRICAS = {"regresion_logistica": modelo_regresion_logistica, "random_forest": modelo_random_forest,
            "xgboost": modelo_xgboost, "lightgbm": modelo_lightgbm}


def fabrica(modelo: str, params: dict | None = None):
    """Modelo nuevo; `params` reemplaza a los parámetros fijos."""
    return FABRICAS[modelo](params) if params else FABRICAS[modelo]()


# ============================================================ Validación por folds
def metricas_fold(y_true, y_score) -> dict:
    m = me.metricas(y_true, y_score)
    return {"auc": m["auc"], "gini": m["gini"], "ks": m["ks"], "pr_auc": m["pr_auc"],
            "recall_alerta": me.recall_a_tasa_alerta(y_true, y_score, cfg.TASA_ALERTA_ABLACION)}


def importancia_shap(modelo, X_val: pd.DataFrame, n: int, semilla: int) -> pd.Series:
    """Media del |valor SHAP| por variable en una muestra de validación (TreeSHAP de LightGBM)."""
    muestra = X_val.sample(n=min(n, len(X_val)), random_state=semilla)
    contrib = modelo.predict(muestra, pred_contrib=True)
    return pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=X_val.columns)   # la última columna es el valor base


def evaluar_folds(X: pd.DataFrame, y: np.ndarray, folds: list, fabrica_modelo, con_shap: bool = False):
    """Entrena en cada fold y evalúa en su validación. Devuelve (métricas por fold, predicciones OOF, SHAP por fold)."""
    oof = np.full(len(y), np.nan)
    filas, shaps = [], []
    for k, (tr, va_) in enumerate(folds, start=1):
        t0 = time.time()
        modelo = fabrica_modelo()
        modelo.fit(X.iloc[tr], y[tr])
        s = modelo.predict_proba(X.iloc[va_])[:, 1]
        oof[va_] = s
        fila = metricas_fold(y[va_], s)
        fila.update({"fold": k, "n_entrenamiento": len(tr), "n_validacion": len(va_), "segundos": round(time.time() - t0, 1)})
        filas.append(fila)
        if con_shap:
            shaps.append(importancia_shap(modelo, X.iloc[va_], cfg.N_SHAP_POR_FOLD, cfg.SEMILLA + k))
    return pd.DataFrame(filas), oof, shaps


def _leer(nombre: str) -> pd.DataFrame:
    ruta = cfg.ARTEFACTOS / nombre
    return pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()


# ============================================================ Ablación: ¿aportan las variables construidas?
MODELOS_ABLACION = ("regresion_logistica", "lightgbm")
VARIANTES = ("base", "base_sbs")
ARCHIVO_ABLACION, ARCHIVO_SHAP = "ablacion_folds.csv", "ablacion_shap.csv"


def ejecutar_ablacion(app_train, crudas, construidas, esc, split, reanudar: bool = True, log=print):
    """Compara Base contra Base + construidas (2 escenarios x 2 variantes x 2 modelos x 5 folds).

    Devuelve las métricas por fold y el SHAP de LightGBM con Base + construidas.
    """
    cfg.crear_carpetas()
    app_train, y, folds = preparar_entrenamiento(app_train, split)
    folds_df = _leer(ARCHIVO_ABLACION) if reanudar else pd.DataFrame()
    shap_df = _leer(ARCHIVO_SHAP) if reanudar else pd.DataFrame()
    hechas = set() if folds_df.empty else set(zip(folds_df["escenario"], folds_df["modelo"], folds_df["variante"]))

    for escenario in cfg.ESCENARIOS:
        for variante in VARIANTES:
            X = matriz_escenario(app_train, crudas, construidas, esc, escenario, con_sbs=(variante == "base_sbs"))
            for modelo in MODELOS_ABLACION:
                clave = (escenario, modelo, variante)
                if clave in hechas:
                    log(f"[omitida: ya estaba] {clave}")
                    continue
                con_shap = (variante == "base_sbs" and modelo == "lightgbm")
                t0 = time.time()
                f, _, shaps = evaluar_folds(X, y, folds, FABRICAS[modelo], con_shap=con_shap)
                f.insert(0, "variante", variante)
                f.insert(0, "modelo", modelo)
                f.insert(0, "escenario", escenario)
                f["n_variables"] = X.shape[1]
                folds_df = pd.concat([folds_df, f], ignore_index=True)
                folds_df.to_csv(cfg.ARTEFACTOS / ARCHIVO_ABLACION, index=False)
                if con_shap:
                    nuevos = pd.concat([s.rename("shap_abs_medio").rename_axis("variable").reset_index()
                                        .assign(escenario=escenario, fold=k) for k, s in enumerate(shaps, start=1)],
                                       ignore_index=True)
                    shap_df = pd.concat([shap_df, nuevos], ignore_index=True)
                    shap_df.to_csv(cfg.ARTEFACTOS / ARCHIVO_SHAP, index=False)
                log(f"{clave}: {X.shape[1]} variables | AUC medio {f['auc'].mean():.4f} | {time.time() - t0:.0f} s")
    return folds_df, shap_df


def resumir_ablacion(folds: pd.DataFrame) -> pd.DataFrame:
    """Por escenario y modelo: media de Base y de Base + construidas, y la diferencia fold por fold."""
    filas = []
    for (escenario, modelo), g in folds.groupby(["escenario", "modelo"]):
        base, sbs = g[g["variante"] == "base"].set_index("fold"), g[g["variante"] == "base_sbs"].set_index("fold")
        comunes = base.index.intersection(sbs.index)
        for m in METRICAS:
            b, s = base.loc[comunes, m], sbs.loc[comunes, m]
            d = s - b
            filas.append({"escenario": escenario, "modelo": modelo, "metrica": m,
                          "base_media": b.mean(), "base_sd": b.std(ddof=1), "base_sbs_media": s.mean(), "base_sbs_sd": s.std(ddof=1),
                          "delta_media": d.mean(), "delta_sd": d.std(ddof=1),
                          "folds_mejora": int((d > 0).sum()), "n_folds": int(len(comunes))})
    return pd.DataFrame(filas)


def resumir_shap(shap_df: pd.DataFrame, escenario: str) -> pd.DataFrame:
    """Importancia media entre folds, con ranking y marca de variable construida."""
    t = shap_df[shap_df["escenario"] == escenario].groupby("variable")["shap_abs_medio"].agg(["mean", "std"]).reset_index()
    t.columns = ["variable", "shap_medio", "shap_sd"]
    t = t.sort_values("shap_medio", ascending=False).reset_index(drop=True)
    t["ranking"] = np.arange(1, len(t) + 1)
    t["es_construida"] = t["variable"].isin(va.NOMBRES_CONSTRUIDAS)
    t["pct_del_total"] = t["shap_medio"] / t["shap_medio"].sum() * 100
    return t


# ============================================================ Comparación de los 4 modelos
ARCHIVO_COMPARACION = "comparacion_folds.csv"


def ruta_oof(escenario: str, modelo: str):
    return cfg.ARTEFACTOS / f"oof_baseline_{escenario}_{modelo}.csv"


def ejecutar_comparacion(app_train, crudas, construidas, esc, split, reanudar: bool = True, log=print) -> pd.DataFrame:
    """4 modelos x 2 escenarios x 5 folds, con parámetros fijos. Guarda las predicciones OOF de cada modelo."""
    cfg.crear_carpetas()
    app_train, y, folds = preparar_entrenamiento(app_train, split)
    fold_de_fila = np.zeros(len(y), dtype=int)
    for k, (_, va_) in enumerate(folds, start=1):
        fold_de_fila[va_] = k
    folds_df = _leer(ARCHIVO_COMPARACION) if reanudar else pd.DataFrame()
    hechas = set() if folds_df.empty else set(zip(folds_df["escenario"], folds_df["modelo"]))

    for escenario in cfg.ESCENARIOS:
        X = matriz_escenario(app_train, crudas, construidas, esc, escenario, con_sbs=True)
        for modelo in cfg.MODELOS:
            clave = (escenario, modelo)
            if clave in hechas and ruta_oof(*clave).exists():
                log(f"[omitida: ya estaba] {clave}")
                continue
            t0 = time.time()
            f, oof, _ = evaluar_folds(X, y, folds, FABRICAS[modelo])
            f.insert(0, "modelo", modelo)
            f.insert(0, "escenario", escenario)
            f["n_variables"] = X.shape[1]
            pd.DataFrame({ID: app_train[ID].to_numpy(), "fold": fold_de_fila, "score": oof}).to_csv(ruta_oof(*clave), index=False)
            if folds_df.empty:
                folds_df = f.reset_index(drop=True)
            else:
                resto = folds_df[~((folds_df["escenario"] == escenario) & (folds_df["modelo"] == modelo))]
                folds_df = pd.concat([resto, f], ignore_index=True)
            folds_df.to_csv(cfg.ARTEFACTOS / ARCHIVO_COMPARACION, index=False)
            log(f"{clave}: {X.shape[1]} variables | AUC medio {f['auc'].mean():.4f} | {time.time() - t0:.0f} s")
    return folds_df


def resumir_comparacion(folds: pd.DataFrame) -> pd.DataFrame:
    """Media y desviación entre folds de cada métrica por escenario y modelo, con el puesto por AUC."""
    filas = []
    for (escenario, modelo), g in folds.groupby(["escenario", "modelo"]):
        fila = {"escenario": escenario, "modelo": modelo, "n_folds": int(len(g)),
                "n_variables": int(g["n_variables"].iloc[0]), "segundos_por_fold": float(g["segundos"].mean())}
        for m in METRICAS:
            fila[f"{m}_media"], fila[f"{m}_sd"] = float(g[m].mean()), float(g[m].std(ddof=1))
        filas.append(fila)
    t = pd.DataFrame(filas)
    t["puesto_auc"] = t.groupby("escenario")["auc_media"].rank(ascending=False, method="min").astype(int)
    return t.sort_values(["escenario", "puesto_auc"]).reset_index(drop=True)


def diferencias_contra_mejor(folds: pd.DataFrame, metrica: str = "auc") -> pd.DataFrame:
    """Diferencia fold por fold entre el mejor modelo y cada uno de los demás (positivo = el mejor es superior)."""
    filas = []
    for escenario, g in folds.groupby("escenario"):
        medias = g.groupby("modelo")[metrica].mean()
        mejor = medias.idxmax()
        base = g[g["modelo"] == mejor].set_index("fold")[metrica]
        for otro in medias.index:
            if otro == mejor:
                continue
            o = g[g["modelo"] == otro].set_index("fold")[metrica]
            comunes = base.index.intersection(o.index)
            d = base.loc[comunes] - o.loc[comunes]
            filas.append({"escenario": escenario, "metrica": metrica, "mejor": mejor, "otro": otro,
                          "delta_media": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                          "folds_gana": int((d > 0).sum()), "n_folds": int(len(comunes))})
    return pd.DataFrame(filas)


# ============================================================ Selección del ganador y afinado
def seleccionar_ganador(folds: pd.DataFrame, escenario: str, min_folds: int = cfg.FOLDS_MIN_GANADOR) -> dict:
    """Gana el mejor AUC medio. Si no supera a otro modelo en al menos 4 de 5 folds hay empate y desempata KS, PR-AUC y recall."""
    g = folds[folds["escenario"] == escenario]
    medias = g.groupby("modelo")[["auc", "ks", "pr_auc", "recall_alerta"]].mean()
    mejor = medias["auc"].idxmax()
    base = g[g["modelo"] == mejor].set_index("fold")["auc"]
    candidatos, detalle = [mejor], []
    for otro in medias.index:
        if otro == mejor:
            continue
        o = g[g["modelo"] == otro].set_index("fold")["auc"]
        comunes = base.index.intersection(o.index)
        gana = int(((base.loc[comunes] - o.loc[comunes]) > 0).sum())
        detalle.append({"otro": otro, "folds_gana_el_mejor": gana, "n_folds": int(len(comunes))})
        if gana < min_folds:
            candidatos.append(otro)
    if len(candidatos) > 1:
        ganador = str(medias.loc[candidatos].sort_values(["ks", "pr_auc", "recall_alerta"], ascending=False).index[0])
    else:
        ganador = str(mejor)
    return {"escenario": escenario, "ganador": ganador, "mejor_por_auc": str(mejor), "candidatos": [str(c) for c in candidatos],
            "empate_tecnico": len(candidatos) > 1, "min_folds": min_folds, "detalle": detalle}


def espacios_de_busqueda() -> dict:
    from scipy.stats import loguniform
    return {
        "lightgbm": {
            "num_leaves": [15, 31, 63, 127], "learning_rate": loguniform(0.02, 0.1), "n_estimators": [200, 300, 400, 600, 800],
            "min_child_samples": [50, 100, 200, 400], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.4, 0.6, 0.8],
            "reg_lambda": loguniform(0.1, 30), "reg_alpha": [0.0, 0.1, 1.0, 5.0],
        },
        "xgboost": {
            "max_depth": [3, 4, 5, 6, 8], "learning_rate": loguniform(0.02, 0.1), "n_estimators": [200, 300, 400, 600, 800],
            "min_child_weight": [1, 5, 10, 30], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.4, 0.6, 0.8],
            "reg_lambda": loguniform(0.1, 30), "gamma": [0.0, 0.5, 2.0],
        },
        "random_forest": {
            "n_estimators": [200, 300, 500], "min_samples_leaf": [20, 50, 100, 200],
            "max_features": ["sqrt", 0.1, 0.2, 0.35], "max_depth": [None, 12, 20],
        },
        "regresion_logistica": {"C": loguniform(1e-3, 1.0)},
    }


def _nativos(params: dict) -> dict:
    """Tipos de Python (no de numpy), para poder guardar los parámetros en JSON."""
    return {k: int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v for k, v in params.items()}


def configuraciones(modelo: str, n: int, semilla: int = cfg.SEMILLA) -> list[dict]:
    """`n` configuraciones aleatorias reproducibles."""
    from sklearn.model_selection import ParameterSampler
    return [_nativos(p) for p in ParameterSampler(espacios_de_busqueda()[modelo], n_iter=n, random_state=semilla)]


def _ruta_busqueda(e): return cfg.ARTEFACTOS / f"busqueda_{e}.csv"        # noqa: E704
def _ruta_afinado(e): return cfg.ARTEFACTOS / f"oof_afinado_{e}.csv"      # noqa: E704
def _ruta_meta(e): return cfg.ARTEFACTOS / f"afinado_{e}.json"            # noqa: E704


def buscar_hiperparametros(escenario, modelo, X, y, ids, folds, folds_baseline, n_config: int = cfg.N_CONFIG_BUSQUEDA,
                           reanudar: bool = True, log=print):
    """Búsqueda aleatoria solo sobre el ganador. La configuración 0 es el Baseline (se copia de la comparación).

    Devuelve (tabla por configuración y fold, datos de la mejor). Guarda el OOF de la mejor configuración.
    """
    cfg.crear_carpetas()
    ruta = _ruta_busqueda(escenario)
    tabla = pd.read_csv(ruta) if (reanudar and ruta.exists()) else pd.DataFrame()
    if not tabla.empty and (tabla["modelo"].iloc[0] != modelo or tabla["escenario"].iloc[0] != escenario):
        raise ValueError(f"busqueda_{escenario}.csv pertenece a otro modelo; bórralo o usa reanudar=False.")
    fold_de_fila = np.zeros(len(y), dtype=int)
    for k, (_, va_) in enumerate(folds, start=1):
        fold_de_fila[va_] = k

    def guardar_oof(oof):
        pd.DataFrame({ID: ids, "fold": fold_de_fila, "score": oof}).to_csv(_ruta_afinado(escenario), index=False)

    if tabla.empty:
        base = folds_baseline[(folds_baseline["escenario"] == escenario) & (folds_baseline["modelo"] == modelo)].copy()
        if len(base) != len(folds):
            raise ValueError("Faltan folds del Baseline en la comparación para este modelo y escenario.")
        tabla = base[["fold", *METRICAS, "segundos"]].assign(config=0, params="{}", escenario=escenario, modelo=modelo)
        o = pd.read_csv(ruta_oof(escenario, modelo), dtype={ID: "int64"})
        if not np.array_equal(o[ID].to_numpy(), ids):
            raise ValueError("El OOF del Baseline no tiene las solicitudes en el mismo orden.")
        guardar_oof(o["score"].to_numpy())
        tabla.to_csv(ruta, index=False)

    hechas = set(tabla["config"].unique())
    for i, params in enumerate(configuraciones(modelo, n_config), start=1):
        if i in hechas:
            log(f"[omitida: ya estaba] configuración {i}")
            continue
        t0 = time.time()
        f, oof, _ = evaluar_folds(X, y, folds, partial(fabrica, modelo, params))
        f = f[["fold", *METRICAS, "segundos"]].assign(config=i, params=json.dumps(params), escenario=escenario, modelo=modelo)
        previo = tabla.groupby("config")["auc"].mean().max()
        tabla = pd.concat([tabla, f], ignore_index=True)
        tabla.to_csv(ruta, index=False)
        nueva_mejor = f["auc"].mean() > previo
        if nueva_mejor:
            guardar_oof(oof)
        log(f"configuración {i}/{n_config}: AUC medio {f['auc'].mean():.4f}{'  <- mejor hasta ahora' if nueva_mejor else ''} | {time.time() - t0:.0f} s")

    mejor = int(tabla.groupby("config")["auc"].mean().idxmax())
    params_mejor = json.loads(tabla.loc[tabla["config"] == mejor, "params"].iloc[0])
    meta = {"escenario": escenario, "modelo": modelo, "config": mejor, "params": params_mejor,
            "es_baseline": mejor == 0, "n_config": int(n_config)}
    _ruta_meta(escenario).write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return tabla, meta


def resumir_busqueda(tabla: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Una fila por configuración: media y desviación de cada métrica, ordenada por AUC."""
    filas = []
    for c, g in tabla.groupby("config"):
        fila = {"config": int(c), "es_baseline": int(c) == 0, "es_la_elegida": int(c) == meta["config"], "params": g["params"].iloc[0]}
        for m in METRICAS:
            fila[f"{m}_media"], fila[f"{m}_sd"] = float(g[m].mean()), float(g[m].std(ddof=1))
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("auc_media", ascending=False).reset_index(drop=True)


def comparar_afinado(tabla: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Diferencia fold por fold entre la configuración elegida y el Baseline (cero si la elegida es el Baseline)."""
    base = tabla[tabla["config"] == 0].set_index("fold")
    elegida = tabla[tabla["config"] == meta["config"]].set_index("fold")
    comunes = base.index.intersection(elegida.index)
    filas = []
    for m in METRICAS:
        d = elegida.loc[comunes, m] - base.loc[comunes, m]
        filas.append({"escenario": meta["escenario"], "modelo": meta["modelo"], "metrica": m,
                      "baseline_media": float(base.loc[comunes, m].mean()), "elegida_media": float(elegida.loc[comunes, m].mean()),
                      "delta_media": float(d.mean()), "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                      "folds_mejora": int((d > 0).sum()), "n_folds": int(len(comunes))})
    return pd.DataFrame(filas)


def cargar_oof_afinado(escenario: str, app_train: pd.DataFrame) -> pd.DataFrame:
    """OOF del modelo final: SK_ID_CURR, TARGET, fold y score, en el orden de `app_train`."""
    o = pd.read_csv(_ruta_afinado(escenario), dtype={ID: "int64"})
    salida = app_train[[ID, Y]].reset_index(drop=True).merge(o, on=ID, how="left", validate="one_to_one")
    if salida["score"].isna().any():
        raise ValueError("Hay solicitudes sin predicción OOF del modelo final.")
    return salida


# ============================================================ Congelado del modelo y el umbral
def niveles_categoricos(X: pd.DataFrame) -> dict:
    return {c: [str(v) for v in X[c].cat.categories] for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)}


def alinear_categorias(X: pd.DataFrame, niveles: dict) -> pd.DataFrame:
    """Fuerza las categorías a las del entrenamiento; lo que no estaba pasa a nulo."""
    X = X.copy()
    for c, cats in niveles.items():
        valores = X[c].astype("object")
        X[c] = pd.Categorical(valores.where(valores.isin(cats), None), categories=cats)
    return X


def huella_particion(split: pd.DataFrame) -> str:
    """Código corto de la partición: si cambia, la huella cambia."""
    return hashlib.sha256(split.sort_values(ID).to_csv(index=False).encode()).hexdigest()[:16]


def congelar(escenario, modelo, params, X_train, y_train, ids_train, split, umbral: float, info: dict) -> dict:
    """Entrena el modelo final con todo el 80 % y lo guarda con su umbral. Después no se cambia nada."""
    import joblib
    if (split.set_index(ID).reindex(ids_train)["particion"] != "entrenamiento").any():
        raise ValueError("Solo se puede congelar con solicitudes de la partición de entrenamiento.")
    t0 = time.time()
    m = fabrica(modelo, params)
    m.fit(X_train, y_train)
    carpeta = cfg.ARTEFACTOS / "modelos"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_modelo = carpeta / f"final_{escenario}.joblib"
    joblib.dump({"modelo": m, "columnas": list(X_train.columns), "niveles": niveles_categoricos(X_train)}, ruta_modelo)
    registro = {"escenario": escenario, "modelo": modelo, "params": params, "umbral": float(umbral),
                "recall_objetivo": cfg.RECALL_OBJETIVO, "n_entrenamiento": int(len(y_train)), "n_variables": int(X_train.shape[1]),
                "archivo_modelo": ruta_modelo.name, "huella_particion": huella_particion(split),
                "segundos_ajuste": round(time.time() - t0, 1), "versiones": cfg.mostrar_entorno()["versiones"], **info}
    ruta_json = cfg.ARTEFACTOS / "congelado.json"
    total = json.loads(ruta_json.read_text(encoding="utf-8")) if ruta_json.exists() else {}
    total[escenario] = registro
    ruta_json.write_text(json.dumps(total, indent=1, ensure_ascii=False), encoding="utf-8")
    return registro


def cargar_congelado(escenario: str) -> tuple[dict, dict]:
    """(paquete con modelo, columnas y niveles; registro con umbral y parámetros)."""
    import joblib
    ruta_json = cfg.ARTEFACTOS / "congelado.json"
    if not ruta_json.exists():
        raise FileNotFoundError("No hay modelos congelados: ejecuta el notebook 04.")
    registro = json.loads(ruta_json.read_text(encoding="utf-8"))[escenario]
    return joblib.load(cfg.ARTEFACTOS / "modelos" / registro["archivo_modelo"]), registro
