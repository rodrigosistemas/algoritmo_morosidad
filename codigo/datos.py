"""Datos: lectura de los CSV, partición 80/20 con folds y descripción básica (EDA)."""
from __future__ import annotations

import json
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as cfg

LIMITE_INT32 = np.iinfo(np.int32).max
LIMITE_INT16 = np.iinfo(np.int16).max
CHUNK = 1_000_000                    # filas por bloque en las tablas grandes
COLUMNA_CLIENTE = "SK_ID_CURR"


# ============================================================ Lectura
def ruta_tabla(nombre: str):
    ruta = cfg.DATOS_CRUDOS / cfg.TABLAS_CRUDAS[nombre]
    if not ruta.exists():
        raise FileNotFoundError(f"No encuentro {ruta}. Revisa TESIS_DATOS o config.DATOS_CRUDOS.")
    return ruta


def perfilar_tabla(nombre: str, chunksize: int = CHUNK) -> dict:
    """Recorre la tabla por bloques y devuelve filas y, por columna, tipo, nulos, mínimo y máximo."""
    filas, cols = 0, {}
    for bloque in pd.read_csv(ruta_tabla(nombre), chunksize=chunksize, low_memory=False):
        filas += len(bloque)
        for c in bloque.columns:
            serie = bloque[c]
            info = cols.setdefault(c, {"dtype": None, "nulos": 0, "min": None, "max": None})
            info["nulos"] += int(serie.isna().sum())
            tipo = {"i": "int", "u": "int", "f": "float", "b": "bool"}.get(serie.dtype.kind, "object")
            previo = info["dtype"]
            if previo is None:
                info["dtype"] = tipo
            elif previo != tipo:       # entero en un bloque y decimal en otro (por nulos): decimal
                info["dtype"] = "float" if {previo, tipo} <= {"int", "float"} else "object"
            if tipo in ("int", "float") and serie.notna().any():
                mn, mx = float(serie.min()), float(serie.max())
                info["min"] = mn if info["min"] is None else min(info["min"], mn)
                info["max"] = mx if info["max"] is None else max(info["max"], mx)
    return {"filas": filas, "columnas": cols}


def tipos_desde_perfil(perfil: dict) -> dict:
    """Tipos livianos para ahorrar memoria: enteros sin nulos en int16/int32 y texto en category."""
    tipos = {}
    for c, info in perfil["columnas"].items():
        if info["dtype"] == "int" and info["nulos"] == 0 and info["min"] is not None:
            mx = max(abs(info["max"]), abs(info["min"]))
            tipos[c] = "int16" if mx <= LIMITE_INT16 else "int32" if mx <= LIMITE_INT32 else "int64"
        elif info["dtype"] == "object":
            tipos[c] = "category"
        elif info["dtype"] == "float":
            tipos[c] = "float64"
    return tipos


def guardar_tipos(tipos_por_tabla: dict) -> None:
    cfg.crear_carpetas()
    cfg.ARCHIVO_TIPOS.write_text(json.dumps(tipos_por_tabla, indent=1, ensure_ascii=False), encoding="utf-8")


def cargar_tipos(nombre: str) -> dict:
    if not cfg.ARCHIVO_TIPOS.exists():
        return {}
    return json.loads(cfg.ARCHIVO_TIPOS.read_text(encoding="utf-8")).get(nombre, {})


def iterar_tabla(nombre: str, usecols=None, chunksize: int = CHUNK, ids_curr=None, ids_bureau=None) -> Iterator[pd.DataFrame]:
    """Lee la tabla por bloques con tipos livianos. Filtra por SK_ID_CURR (o por SK_ID_BUREAU en bureau_balance)."""
    tipos = cargar_tipos(nombre)
    if usecols is not None:
        tipos = {c: t for c, t in tipos.items() if c in usecols}
    set_curr = None if ids_curr is None else set(np.asarray(ids_curr).tolist())
    set_bureau = None if ids_bureau is None else set(np.asarray(ids_bureau).tolist())
    for bloque in pd.read_csv(ruta_tabla(nombre), usecols=usecols, dtype=tipos or None, chunksize=chunksize, low_memory=False):
        if set_curr is not None and COLUMNA_CLIENTE in bloque.columns:
            bloque = bloque[bloque[COLUMNA_CLIENTE].isin(set_curr)]
        if set_bureau is not None and "SK_ID_BUREAU" in bloque.columns:
            bloque = bloque[bloque["SK_ID_BUREAU"].isin(set_bureau)]
        if len(bloque):
            yield bloque.copy()


def leer_tabla(nombre: str, usecols=None, ids_curr=None, ids_bureau=None, chunksize: int = CHUNK) -> pd.DataFrame:
    bloques = list(iterar_tabla(nombre, usecols, chunksize, ids_curr, ids_bureau))
    if not bloques:
        return pd.DataFrame(columns=usecols or list(pd.read_csv(ruta_tabla(nombre), nrows=0).columns))
    return pd.concat(bloques, ignore_index=True)


# ============================================================ Partición
def crear_particion(app: pd.DataFrame, semilla: int = cfg.SEMILLA, k: int = cfg.K_FOLDS,
                    prop_prueba: float = cfg.PROP_PRUEBA) -> pd.DataFrame:
    """80/20 estratificado por TARGET. Los folds se reparten solo dentro del 80 % (0 = prueba)."""
    ids = app[cfg.ID_SOLICITUD].to_numpy().astype("int64")
    y = app[cfg.OBJETIVO].to_numpy().astype("int64")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("SK_ID_CURR tiene repetidos: no se puede particionar por solicitud.")
    idx = np.arange(len(app))
    idx_entr, _ = train_test_split(idx, test_size=prop_prueba, stratify=y, random_state=semilla)
    split = pd.DataFrame({cfg.ID_SOLICITUD: ids, cfg.OBJETIVO: y, "particion": "prueba", "fold": 0})
    split.loc[idx_entr, "particion"] = "entrenamiento"
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    for numero, (_, idx_valid) in enumerate(skf.split(idx_entr, y[idx_entr]), start=1):
        split.loc[idx_entr[idx_valid], "fold"] = numero
    return split


def verificar_particion(split: pd.DataFrame, app: pd.DataFrame, k: int = cfg.K_FOLDS,
                        prop_prueba: float = cfg.PROP_PRUEBA, tolerancia: float = 0.001) -> dict:
    """Comprueba que la partición cubre todo, no se solapa y mantiene la tasa de mora."""
    assert split[cfg.ID_SOLICITUD].is_unique, "SK_ID_CURR repetido en el split"
    assert set(split[cfg.ID_SOLICITUD]) == set(app[cfg.ID_SOLICITUD]), "el split no cubre toda la población"
    assert set(split["particion"].unique()) == {"entrenamiento", "prueba"}
    n = len(split)
    entr, prueba = split[split["particion"] == "entrenamiento"], split[split["particion"] == "prueba"]
    assert abs(len(prueba) / n - prop_prueba) < 0.001, "la proporción de prueba no es 20 %"
    tasa_total = split[cfg.OBJETIVO].mean()
    assert abs(entr[cfg.OBJETIVO].mean() - tasa_total) < tolerancia, "tasa de TARGET distinta en entrenamiento"
    assert abs(prueba[cfg.OBJETIVO].mean() - tasa_total) < tolerancia, "tasa de TARGET distinta en prueba"
    assert set(entr["fold"].unique()) == set(range(1, k + 1)), "faltan folds en entrenamiento"
    assert (prueba["fold"] == 0).all(), "la prueba no debe tener fold"
    assert (entr.groupby("fold")[cfg.OBJETIVO].mean() - tasa_total).abs().max() < 0.005, "los folds no están estratificados"
    return {"n": n, "entrenamiento": len(entr), "prueba": len(prueba), "tasa_total": float(tasa_total),
            "tasa_entrenamiento": float(entr[cfg.OBJETIVO].mean()), "tasa_prueba": float(prueba[cfg.OBJETIVO].mean())}


def guardar_particion(split: pd.DataFrame) -> None:
    cfg.crear_carpetas()
    split.to_csv(cfg.ARCHIVO_SPLIT, index=False)


def cargar_split() -> pd.DataFrame:
    if not cfg.ARCHIVO_SPLIT.exists():
        raise FileNotFoundError(f"No existe {cfg.ARCHIVO_SPLIT}. Ejecuta primero el notebook 01.")
    return pd.read_csv(cfg.ARCHIVO_SPLIT, dtype={cfg.ID_SOLICITUD: "int64"})


def indices_folds(split: pd.DataFrame, ids_en_orden) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lista [(posiciones de entrenamiento, posiciones de validación)] por fold, en el orden de `ids_en_orden`."""
    folds = split.set_index(cfg.ID_SOLICITUD)["fold"].reindex(ids_en_orden).to_numpy()
    if np.isnan(folds.astype(float)).any() or (folds == 0).any():
        raise ValueError("Hay IDs sin fold (¿incluiste solicitudes de la partición de prueba?).")
    posiciones = np.arange(len(folds))
    return [(posiciones[folds != f], posiciones[folds == f]) for f in range(1, int(folds.max()) + 1)]


# ============================================================ EDA: grupos, nulos y valor centinela
GRUPOS = (
    "Identificador y objetivo", "Tipo de contrato", "Ingreso, monto, cuota y precio del bien", "Perfil sociodemográfico",
    "Empleo y ocupación", "Puntajes de fuentes externas", "Documentos presentados", "Consultas al buró",
    "Círculo social", "Vivienda y edificio", "Región y proceso de solicitud", "Bienes, contacto y trámites",
)
EJEMPLOS = {
    "Ingreso, monto, cuota y precio del bien": "AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE",
    "Perfil sociodemográfico": "DAYS_BIRTH, NAME_EDUCATION_TYPE, NAME_FAMILY_STATUS, CODE_GENDER, …",
    "Empleo y ocupación": "NAME_INCOME_TYPE, OCCUPATION_TYPE, DAYS_EMPLOYED, ORGANIZATION_TYPE",
    "Documentos presentados": "FLAG_DOCUMENT_2 … FLAG_DOCUMENT_21",
    "Consultas al buró": "AMT_REQ_CREDIT_BUREAU_HOUR … AMT_REQ_CREDIT_BUREAU_YEAR",
    "Círculo social": "OBS_30_CNT_SOCIAL_CIRCLE, DEF_30_CNT_SOCIAL_CIRCLE, …",
    "Vivienda y edificio": "APARTMENTS_AVG, LIVINGAREA_MODE, FLOORSMAX_MEDI, …",
    "Región y proceso de solicitud": "REGION_RATING_CLIENT, REG_CITY_NOT_WORK_CITY, HOUR_APPR_PROCESS_START, …",
    "Bienes, contacto y trámites": "FLAG_OWN_CAR, FLAG_OWN_REALTY, DAYS_REGISTRATION, FLAG_EMAIL, …",
}


def grupo_variable(c: str) -> str:
    """Grupo temático de una columna de application_train."""
    if c in (cfg.ID_SOLICITUD, cfg.OBJETIVO):
        return "Identificador y objetivo"
    if c == "NAME_CONTRACT_TYPE":
        return "Tipo de contrato"
    if c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        return "Ingreso, monto, cuota y precio del bien"
    if c in ("CODE_GENDER", "DAYS_BIRTH", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "NAME_FAMILY_STATUS",
             "NAME_EDUCATION_TYPE", "NAME_TYPE_SUITE", "NAME_HOUSING_TYPE"):
        return "Perfil sociodemográfico"
    if c in ("NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "DAYS_EMPLOYED"):
        return "Empleo y ocupación"
    if c.startswith("EXT_SOURCE"):
        return "Puntajes de fuentes externas"
    if c.startswith("FLAG_DOCUMENT"):
        return "Documentos presentados"
    if c.startswith("AMT_REQ_CREDIT_BUREAU"):
        return "Consultas al buró"
    if "SOCIAL_CIRCLE" in c:
        return "Círculo social"
    if c.endswith(("_AVG", "_MODE", "_MEDI")):
        return "Vivienda y edificio"
    if c.startswith(("REGION", "REG_", "LIVE_", "WEEKDAY", "HOUR_APPR")):
        return "Región y proceso de solicitud"
    return "Bienes, contacto y trámites"


def es_solo_a(columna: str) -> bool:
    """True si la columna solo existe en el escenario A (buró o terceros)."""
    return any(p in columna for p in cfg.PATRONES_SOLO_A)


def asignar_grupos(columnas) -> pd.Series:
    return pd.Series({c: grupo_variable(c) for c in columnas}, name="grupo")


def tabla_grupos(columnas) -> pd.DataFrame:
    """Número de columnas por grupo, con ejemplos y el escenario donde se usan."""
    grupos = asignar_grupos(columnas)
    filas = []
    for g in GRUPOS:
        cols = list(grupos[grupos == g].index)
        if not cols:
            continue
        if all(es_solo_a(c) for c in cols):
            escenario = "Solo A"
        elif g == "Identificador y objetivo":
            escenario = "—"
        else:
            escenario = "A y B"
        filas.append((g, len(cols), EJEMPLOS.get(g, ", ".join(cols)), escenario))
    filas.append(("Total", int(sum(f[1] for f in filas)), "", ""))
    return pd.DataFrame(filas, columns=["Grupo de variables", "N.º de columnas", "Ejemplos", "Escenario"])


def nulos_por_grupo(df: pd.DataFrame) -> pd.DataFrame:
    """Por grupo: columnas, % medio de nulos, % máximo y columnas con más de 50 % de nulos."""
    tabla = (pd.DataFrame({"grupo": asignar_grupos(df.columns), "pct": df.isna().mean() * 100})
             .groupby("grupo")
             .agg(n_columnas=("pct", "size"), pct_medio=("pct", "mean"), pct_max=("pct", "max"),
                  columnas_mayor_50=("pct", lambda s: int((s > 50).sum())))
             .reset_index())
    return tabla.sort_values("pct_medio", ascending=False).reset_index(drop=True)


def centinela_days_employed(app: pd.DataFrame) -> dict:
    """Cifras del valor 365243 de DAYS_EMPLOYED (equivale a 1.000 años: es un marcador, no un dato)."""
    dias = app["DAYS_EMPLOYED"]
    cent = dias == 365243
    n_cent = int(cent.sum())
    n_pens = int((cent & (app["NAME_INCOME_TYPE"].astype("object") == "Pensioner")).sum())
    return {"n": len(app), "n_centinela": n_cent, "pct_centinela": n_cent / len(app),
            "n_centinela_pensionistas": n_pens, "pct_centinela_pensionistas": (n_pens / n_cent) if n_cent else float("nan"),
            "anios_validos": (-dias[~cent] / 365.25)}
