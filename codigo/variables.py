"""Variables construidas desde la normativa (Res. SBS 11356 y 6941, art. 1561) y escenarios A y B.

Solo se usan registros anteriores a la solicitud, para no filtrar información del futuro.
Todo se calcula por cliente sin mirar TARGET, así que se hace una sola vez para toda la población.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as cfg
import datos as da

ID = cfg.ID_SOLICITUD
RES_6941 = "Res. SBS 6941-2008"
RES_11356 = "Res. SBS 11356-2008"
ART_1561 = "Art. 1561 Código Civil"
LIT_LTV = "Literatura: Ali et al. (2021); Özturkkal y Wahlstrøm (2025)"
SIN_NORMA = "— (agregado crudo)"


# ============================================================ Catálogo de variables
@dataclass(frozen=True)
class Var:
    nombre: str
    familia: str          # "cruda" (agregado sin transformar) o "construida"
    norma: str
    origen: str
    formula: str
    escenario: str        # "A" o "A y B"
    nota: str = ""


def _cruda(nombre, origen, formula):
    return Var(nombre, "cruda", SIN_NORMA, origen, formula, "A")


CATALOGO: tuple[Var, ...] = (
    # Agregados crudos: la "Base" del escenario A
    _cruda("buro_n", "bureau", "Número de créditos en el buró"),
    _cruda("buro_suma_credito", "bureau", "Suma de AMT_CREDIT_SUM"),
    _cruda("buro_suma_deuda", "bureau", "Suma de AMT_CREDIT_SUM_DEBT"),
    _cruda("buro_media_days_credit", "bureau", "Media de DAYS_CREDIT"),
    _cruda("buro_max_dias_vencido", "bureau", "Máximo de CREDIT_DAY_OVERDUE"),
    _cruda("buro_suma_monto_vencido", "bureau", "Suma de AMT_CREDIT_SUM_OVERDUE"),
    _cruda("buro_max_monto_vencido", "bureau", "Máximo de AMT_CREDIT_MAX_OVERDUE"),
    _cruda("buro_suma_prolongaciones", "bureau", "Suma de CNT_CREDIT_PROLONG"),
    _cruda("prev_n", "previous_application", "Número de solicitudes previas"),
    _cruda("prev_n_aprobadas", "previous_application", "Solicitudes previas con NAME_CONTRACT_STATUS = Approved"),
    _cruda("prev_n_rechazadas", "previous_application", "Solicitudes previas con NAME_CONTRACT_STATUS = Refused"),
    _cruda("prev_media_credito", "previous_application", "Media de AMT_CREDIT"),
    _cruda("prev_media_anualidad", "previous_application", "Media de AMT_ANNUITY"),
    _cruda("cuotas_n", "installments_payments", "Número de cuotas previas registradas"),
    _cruda("cuotas_media_instalado", "installments_payments", "Media de AMT_INSTALMENT"),
    _cruda("cuotas_media_pagado", "installments_payments", "Media de AMT_PAYMENT"),
    _cruda("pos_n", "pos_cash_balance", "Número de registros mensuales"),
    _cruda("pos_media_dpd", "pos_cash_balance", "Media de SK_DPD"),
    _cruda("pos_max_dpd", "pos_cash_balance", "Máximo de SK_DPD"),
    _cruda("tarjeta_n", "credit_card_balance", "Número de registros mensuales"),
    _cruda("tarjeta_media_saldo", "credit_card_balance", "Media de AMT_BALANCE"),
    _cruda("tarjeta_media_limite", "credit_card_balance", "Media de AMT_CREDIT_LIMIT_ACTUAL"),
    _cruda("tarjeta_media_dpd", "credit_card_balance", "Media de SK_DPD"),
    _cruda("tarjeta_max_dpd", "credit_card_balance", "Máximo de SK_DPD"),
    _cruda("balance_n_meses", "bureau_balance", "Número de meses con saldo registrado"),
    # Construidas en A y B
    Var("cuota_sobre_ingreso", "construida", RES_6941, "application", "AMT_ANNUITY / AMT_INCOME_TOTAL", "A y B",
        "El dataset no indica el periodo del ingreso"),
    Var("credito_sobre_ingreso", "construida", RES_6941, "application", "AMT_CREDIT / AMT_INCOME_TOTAL", "A y B"),
    Var("prestamo_sobre_valor", "construida", LIT_LTV, "application", "AMT_CREDIT / AMT_GOODS_PRICE", "A y B",
        "Viene de la literatura; no hay norma SBS que lo respalde"),
    # Construidas solo en A: Res. 6941
    Var("deuda_total_sobre_ingreso", "construida", RES_6941, "application + bureau",
        "(AMT_CREDIT + suma de AMT_CREDIT_SUM_DEBT de créditos activos, con piso 0) / AMT_INCOME_TOTAL", "A"),
    Var("cuota_total_sobre_ingreso", "construida", RES_6941, "application + bureau",
        "(AMT_ANNUITY + suma de AMT_ANNUITY de créditos activos del buró) / AMT_INCOME_TOTAL", "A",
        "AMT_ANNUITY del buró es nula en ~71 % de los registros"),
    Var("n_acreedores_activos", "construida", RES_6941, "bureau", "Créditos del buró con CREDIT_ACTIVE = Active", "A",
        "El buró no dice quién es el acreedor: cada crédito activo cuenta como uno"),
    # Construidas solo en A: Res. 11356
    Var("max_atraso_cuotas_6m", "construida", RES_11356, "installments_payments",
        "Máx. de (DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT) en los últimos 6 meses, piso 0", "A",
        "Cuota sin pago registrado: atraso = −DAYS_INSTALMENT"),
    Var("max_atraso_cuotas_12m", "construida", RES_11356, "installments_payments", "Igual, últimos 12 meses", "A"),
    Var("max_atraso_cuotas_hist", "construida", RES_11356, "installments_payments", "Igual, historial completo", "A"),
    Var("cat_sbs_previa_6m", "construida", RES_11356, "installments_payments (de max_atraso_cuotas_6m)",
        "Categoría de consumo: 0 Normal (≤8 d), 1 CPP (9-30), 2 Deficiente (31-60), 3 Dudoso (61-120), 4 Pérdida (>120)", "A",
        "Nula si no hay cuotas en el periodo"),
    Var("cat_sbs_previa_12m", "construida", RES_11356, "installments_payments (de max_atraso_cuotas_12m)",
        "Igual, últimos 12 meses", "A", "Nula si no hay cuotas en el periodo"),
    Var("n_cuotas_cpp_12m", "construida", RES_11356, "installments_payments", "Cuotas de los últimos 12 meses con atraso de 9 a 30 días", "A"),
    Var("n_cuotas_deficiente_12m", "construida", RES_11356, "installments_payments", "Cuotas de los últimos 12 meses con atraso de 31 a 60 días", "A"),
    Var("n_cuotas_dudoso_12m", "construida", RES_11356, "installments_payments", "Cuotas de los últimos 12 meses con atraso de 61 a 120 días", "A"),
    Var("n_cuotas_perdida_12m", "construida", RES_11356, "installments_payments", "Cuotas de los últimos 12 meses con atraso mayor a 120 días", "A"),
    Var("pct_cuotas_atraso_12m", "construida", RES_11356, "installments_payments",
        "Cuotas de los últimos 12 meses con atraso > 8 días / cuotas de los últimos 12 meses", "A", "Nula si no hay cuotas en el periodo"),
    Var("n_creditos_buro_vencidos_8d", "construida", RES_11356, "bureau", "Créditos del buró con CREDIT_DAY_OVERDUE > 8", "A"),
    Var("n_meses_buro_31mas_12m", "construida", RES_11356, "bureau_balance + bureau",
        "Meses de los últimos 12 con STATUS 2 a 5 (atraso de 31 días o más)", "A"),
    Var("max_estado_buro_12m", "construida", RES_11356, "bureau_balance + bureau",
        "Máx. categoría SBS (0-4) de STATUS en los últimos 12 meses", "A",
        "STATUS 1 va a CPP; 3 y 4 a Dudoso; 5 a Pérdida; 0, C y X a Normal"),
    # Construidas solo en A: art. 1561
    Var("n_cuotas_incumplidas_hist", "construida", ART_1561, "installments_payments",
        "Cuotas previas con atraso > 8 días (o sin pago y vencidas)", "A",
        "El art. 1561 no fija días: el límite de 8 días es una definición propia"),
    Var("n_cuotas_incumplidas_12m", "construida", ART_1561, "installments_payments", "Igual, últimos 12 meses", "A"),
    Var("flag_art1561_hist", "construida", ART_1561, "installments_payments",
        "1 si n_cuotas_incumplidas_hist >= 3 (sucesivas o no)", "A", "0 también para clientes sin historial"),
    Var("flag_art1561_12m", "construida", ART_1561, "installments_payments",
        "1 si n_cuotas_incumplidas_12m >= 3 (sucesivas o no)", "A", "0 también para clientes sin historial"),
)

NOMBRES_CRUDAS = tuple(v.nombre for v in CATALOGO if v.familia == "cruda")
NOMBRES_CONSTRUIDAS = tuple(v.nombre for v in CATALOGO if v.familia == "construida")
NOMBRES_CONSTRUIDAS_B = tuple(v.nombre for v in CATALOGO if v.familia == "construida" and v.escenario == "A y B")

# Columnas que valen 0 (y no nulo) cuando el cliente no tiene registros
COLS_CONTEO = (
    "buro_n", "prev_n", "prev_n_aprobadas", "prev_n_rechazadas", "cuotas_n", "pos_n", "tarjeta_n", "balance_n_meses",
    "n_acreedores_activos", "n_creditos_buro_vencidos_8d", "n_meses_buro_31mas_12m",
    "n_cuotas_cpp_12m", "n_cuotas_deficiente_12m", "n_cuotas_dudoso_12m", "n_cuotas_perdida_12m",
    "n_cuotas_incumplidas_hist", "n_cuotas_incumplidas_12m", "flag_art1561_hist", "flag_art1561_12m",
)


def tabla_catalogo() -> pd.DataFrame:
    """Cada variable con su fórmula, norma, tabla de origen y escenario."""
    return pd.DataFrame([{
        "Variable": v.nombre, "Familia": "Construida" if v.familia == "construida" else "Agregado crudo",
        "Fórmula": v.formula, "Norma o sustento": v.norma, "Tabla de origen": v.origen,
        "Escenario": v.escenario, "Nota": v.nota} for v in CATALOGO])


def escenarios(columnas_app) -> dict:
    """Columnas de cada escenario, separando la Base de las construidas.

    A: application + agregados crudos | B: application sin datos de terceros.
    """
    app = [c for c in columnas_app if c not in (ID, cfg.OBJETIVO) and c not in cfg.VARIABLES_EXCLUIDAS]
    return {
        "A": {"base": app + list(NOMBRES_CRUDAS), "sbs": list(NOMBRES_CONSTRUIDAS)},
        "B": {"base": [c for c in app if not da.es_solo_a(c)], "sbs": list(NOMBRES_CONSTRUIDAS_B)},
        "excluidas": list(cfg.VARIABLES_EXCLUIDAS),
        "patrones_solo_A": list(cfg.PATRONES_SOLO_A),
    }


# ============================================================ Utilidades
def dias_ventana(meses: float) -> float:
    return meses * cfg.DIAS_POR_MES


_LIMITES = np.array([lim for _, lim in cfg.TRAMOS_SBS_CONSUMO if lim is not None], dtype="float64")


def tramo_sbs(dias) -> pd.Series:
    """Categoría SBS de consumo (0 Normal ... 4 Pérdida) según los días de atraso. Los nulos quedan nulos."""
    s = pd.to_numeric(pd.Series(dias), errors="coerce")
    v = s.to_numpy(dtype="float64")
    cod = np.searchsorted(_LIMITES, v, side="left").astype("float64")
    cod[np.isnan(v)] = np.nan
    return pd.Series(cod, index=s.index)


def dividir(num, den) -> pd.Series:
    """num / den, con nulo si el denominador es nulo o no positivo."""
    n = pd.to_numeric(num, errors="coerce").astype("float64")
    d = pd.to_numeric(den, errors="coerce").astype("float64")
    return n / d.where(d > 0)


def _combinar(parciales: list, sumas: list[str], maximos: list[str]) -> pd.DataFrame:
    parciales = [p for p in parciales if p is not None and len(p)]
    if not parciales:
        out = pd.DataFrame(columns=sumas + maximos)
        out.index.name = ID
        return out
    return pd.concat(parciales).groupby(level=0).agg({**{c: "sum" for c in sumas}, **{c: "max" for c in maximos}})


# ============================================================ Solicitud actual (A y B)
def ratios_solicitud(app: pd.DataFrame) -> pd.DataFrame:
    """Cuota/ingreso, crédito/ingreso y préstamo/valor, calculados solo con la solicitud."""
    r = pd.DataFrame({
        "cuota_sobre_ingreso": dividir(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"]),
        "credito_sobre_ingreso": dividir(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"]),
        "prestamo_sobre_valor": dividir(app["AMT_CREDIT"], app["AMT_GOODS_PRICE"]),
    })
    r.index = pd.Index(app[ID].to_numpy(), name=ID)
    return r


# ============================================================ Cuotas pagadas (Res. 11356 y art. 1561)
COLS_CUOTAS = [ID, "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
_SUMAS_CUOTAS = ["n_hist", "n_12", "n_6", "inc_hist", "inc_12", "t1_12", "t2_12", "t3_12", "t4_12", "sum_inst", "sum_pago", "n_pago"]
_MAX_CUOTAS = ["max_hist", "max_12", "max_6"]


def parciales_cuotas(b: pd.DataFrame):
    """Sumas y máximos por cliente de un bloque de cuotas con vencimiento anterior a la solicitud."""
    b = b[b["DAYS_INSTALMENT"] < 0]
    if b.empty:
        return None
    inst = b["DAYS_INSTALMENT"].to_numpy(dtype="float64")
    pago = b["DAYS_ENTRY_PAYMENT"].to_numpy(dtype="float64")
    sin_pago = np.isnan(pago)
    atraso = np.where(sin_pago, -inst, pago - inst)      # sin pago: días vencida a la fecha de solicitud
    en6, en12 = inst >= -dias_ventana(6), inst >= -dias_ventana(12)
    tr = tramo_sbs(atraso).to_numpy()
    inc = atraso > cfg.DIAS_CUOTA_INCUMPLIDA
    monto_pago = b["AMT_PAYMENT"].to_numpy(dtype="float64")
    d = pd.DataFrame({
        ID: b[ID].to_numpy(), "n_hist": 1,
        "n_12": en12.astype("int64"), "n_6": en6.astype("int64"),
        "inc_hist": inc.astype("int64"), "inc_12": (inc & en12).astype("int64"),
        "t1_12": ((tr == 1) & en12).astype("int64"), "t2_12": ((tr == 2) & en12).astype("int64"),
        "t3_12": ((tr == 3) & en12).astype("int64"), "t4_12": ((tr == 4) & en12).astype("int64"),
        "max_hist": atraso, "max_12": np.where(en12, atraso, np.nan), "max_6": np.where(en6, atraso, np.nan),
        "sum_inst": b["AMT_INSTALMENT"].to_numpy(dtype="float64"),
        "sum_pago": monto_pago, "n_pago": (~np.isnan(monto_pago)).astype("int64"),
    })
    return d.groupby(ID).agg(**{c: (c, "sum") for c in _SUMAS_CUOTAS}, **{c: (c, "max") for c in _MAX_CUOTAS})


def features_cuotas(p: pd.DataFrame) -> pd.DataFrame:
    """Variables finales de cuotas a partir de los parciales ya combinados."""
    f = pd.DataFrame(index=p.index)
    f["cuotas_n"] = p["n_hist"]
    f["cuotas_media_instalado"] = p["sum_inst"] / p["n_hist"].where(p["n_hist"] > 0)
    f["cuotas_media_pagado"] = p["sum_pago"] / p["n_pago"].where(p["n_pago"] > 0)
    f["max_atraso_cuotas_hist"] = p["max_hist"].clip(lower=0)
    f["max_atraso_cuotas_12m"] = p["max_12"].clip(lower=0)
    f["max_atraso_cuotas_6m"] = p["max_6"].clip(lower=0)
    f["n_cuotas_cpp_12m"] = p["t1_12"]
    f["n_cuotas_deficiente_12m"] = p["t2_12"]
    f["n_cuotas_dudoso_12m"] = p["t3_12"]
    f["n_cuotas_perdida_12m"] = p["t4_12"]
    f["pct_cuotas_atraso_12m"] = p["inc_12"] / p["n_12"].where(p["n_12"] > 0)
    f["n_cuotas_incumplidas_hist"] = p["inc_hist"]
    f["n_cuotas_incumplidas_12m"] = p["inc_12"]
    f["flag_art1561_hist"] = (p["inc_hist"] >= cfg.MIN_CUOTAS_ART_1561).astype("int64")
    f["flag_art1561_12m"] = (p["inc_12"] >= cfg.MIN_CUOTAS_ART_1561).astype("int64")
    return f


# ============================================================ POS y tarjeta: días de atraso mensuales
EXTRAS_TARJETA = ("AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL")


def _columnas_dpd(extras):
    return ["n", "sum_dpd"] + [f"sum_{e}" for e in extras] + [f"n_{e}" for e in extras]


def parciales_dpd(b: pd.DataFrame, extras: tuple[str, ...] = ()):
    """Sumas y máximos de SK_DPD por cliente, solo de meses anteriores a la solicitud (alimenta agregados crudos)."""
    b = b[b["MONTHS_BALANCE"] <= -1]
    if b.empty:
        return None
    dpd = b["SK_DPD"].to_numpy(dtype="float64")
    datos = {ID: b[ID].to_numpy(), "n": 1, "sum_dpd": dpd, "max_hist": dpd}
    for e in extras:
        v = b[e].to_numpy(dtype="float64")
        datos[f"sum_{e}"] = v
        datos[f"n_{e}"] = (~np.isnan(v)).astype("int64")
    return pd.DataFrame(datos).groupby(ID).agg(**{c: (c, "sum") for c in _columnas_dpd(extras)}, max_hist=("max_hist", "max"))


def combinar_dpd(parciales: list, extras: tuple[str, ...] = ()) -> pd.DataFrame:
    return _combinar(parciales, _columnas_dpd(extras), ["max_hist"])


def features_pos(p: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"pos_n": p["n"], "pos_media_dpd": p["sum_dpd"] / p["n"].where(p["n"] > 0),
                         "pos_max_dpd": p["max_hist"]}, index=p.index)


def features_tarjeta(p: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tarjeta_n": p["n"],
        "tarjeta_media_saldo": p["sum_AMT_BALANCE"] / p["n_AMT_BALANCE"].where(p["n_AMT_BALANCE"] > 0),
        "tarjeta_media_limite": p["sum_AMT_CREDIT_LIMIT_ACTUAL"] / p["n_AMT_CREDIT_LIMIT_ACTUAL"].where(p["n_AMT_CREDIT_LIMIT_ACTUAL"] > 0),
        "tarjeta_media_dpd": p["sum_dpd"] / p["n"].where(p["n"] > 0), "tarjeta_max_dpd": p["max_hist"],
    }, index=p.index)


# ============================================================ Buró (bureau y bureau_balance)
COLS_BURO = [ID, "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_MAX_OVERDUE",
             "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "AMT_ANNUITY"]


def features_buro(b: pd.DataFrame) -> pd.DataFrame:
    """Agregados del buró por cliente, solo de créditos abiertos en o antes de la solicitud."""
    b = b[b["DAYS_CREDIT"] <= 0]
    activo = (b["CREDIT_ACTIVE"].astype("object") == "Active").to_numpy()
    f64 = lambda c: b[c].to_numpy(dtype="float64")                       # noqa: E731
    deuda = np.nan_to_num(f64("AMT_CREDIT_SUM_DEBT"), nan=0.0).clip(min=0)  # piso 0: hay deudas negativas
    cuota = np.nan_to_num(f64("AMT_ANNUITY"), nan=0.0)
    d = pd.DataFrame({
        ID: b[ID].to_numpy(), "n": 1,
        "sum_credito": f64("AMT_CREDIT_SUM"), "sum_deuda": f64("AMT_CREDIT_SUM_DEBT"), "sum_dc": f64("DAYS_CREDIT"),
        "max_venc": f64("CREDIT_DAY_OVERDUE"), "sum_monto_venc": f64("AMT_CREDIT_SUM_OVERDUE"),
        "max_monto_venc": f64("AMT_CREDIT_MAX_OVERDUE"), "sum_prolong": f64("CNT_CREDIT_PROLONG"),
        "act": activo.astype("int64"), "deuda_act": np.where(activo, deuda, 0.0), "cuota_act": np.where(activo, cuota, 0.0),
        "venc8": (f64("CREDIT_DAY_OVERDUE") > cfg.DIAS_CUOTA_INCUMPLIDA).astype("int64"),
    })
    g = d.groupby(ID).agg(
        n=("n", "sum"), sum_credito=("sum_credito", "sum"), sum_deuda=("sum_deuda", "sum"), sum_dc=("sum_dc", "sum"),
        max_venc=("max_venc", "max"), sum_monto_venc=("sum_monto_venc", "sum"), max_monto_venc=("max_monto_venc", "max"),
        sum_prolong=("sum_prolong", "sum"), act=("act", "sum"), deuda_act=("deuda_act", "sum"),
        cuota_act=("cuota_act", "sum"), venc8=("venc8", "sum"),
    )
    return pd.DataFrame({
        "buro_n": g["n"], "buro_suma_credito": g["sum_credito"], "buro_suma_deuda": g["sum_deuda"],
        "buro_media_days_credit": g["sum_dc"] / g["n"], "buro_max_dias_vencido": g["max_venc"],
        "buro_suma_monto_vencido": g["sum_monto_venc"], "buro_max_monto_vencido": g["max_monto_venc"],
        "buro_suma_prolongaciones": g["sum_prolong"],
        "n_acreedores_activos": g["act"], "n_creditos_buro_vencidos_8d": g["venc8"],
        "_deuda_buro_activa": g["deuda_act"], "_cuota_buro_activa": g["cuota_act"],
    }, index=g.index)


_SUMAS_BAL = ["n", "n31_12"]
_MAX_BAL = ["max_est_12"]


def parciales_balance(b: pd.DataFrame, mapa: pd.Series):
    """Parciales de bureau_balance por cliente. `mapa` convierte SK_ID_BUREAU en SK_ID_CURR; los huérfanos se omiten."""
    b = b[b["MONTHS_BALANCE"] <= -1]
    if b.empty:
        return None
    cli = b["SK_ID_BUREAU"].map(mapa)
    ok = cli.notna().to_numpy()
    if not ok.any():
        return None
    b, cli = b[ok], cli[ok].astype("int64")
    mb = b["MONTHS_BALANCE"].to_numpy(dtype="float64")
    est = b["STATUS"].astype(str).map(cfg.MAPA_STATUS_BURO).to_numpy(dtype="float64")
    en12 = mb >= -12
    d = pd.DataFrame({ID: cli.to_numpy(), "n": 1, "n31_12": ((est >= 2) & en12).astype("int64"),
                      "max_est_12": np.where(en12, est, np.nan)})
    return d.groupby(ID).agg(n=("n", "sum"), n31_12=("n31_12", "sum"), max_est_12=("max_est_12", "max"))


def features_balance(p: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"balance_n_meses": p["n"], "n_meses_buro_31mas_12m": p["n31_12"],
                         "max_estado_buro_12m": p["max_est_12"]}, index=p.index)


# ============================================================ Solicitudes previas
COLS_PREVIAS = [ID, "NAME_CONTRACT_STATUS", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_DECISION"]


def features_previas(b: pd.DataFrame) -> pd.DataFrame:
    """Agregados de solicitudes previas, solo las decididas antes de la actual (DAYS_DECISION < 0)."""
    b = b[b["DAYS_DECISION"] < 0]
    estado = b["NAME_CONTRACT_STATUS"].astype("object")
    d = pd.DataFrame({
        ID: b[ID].to_numpy(), "n": 1, "aprob": (estado == "Approved").to_numpy().astype("int64"),
        "rech": (estado == "Refused").to_numpy().astype("int64"),
        "credito": b["AMT_CREDIT"].to_numpy(dtype="float64"), "anual": b["AMT_ANNUITY"].to_numpy(dtype="float64"),
    })
    g = d.groupby(ID).agg(n=("n", "sum"), aprob=("aprob", "sum"), rech=("rech", "sum"),
                          credito=("credito", "mean"), anual=("anual", "mean"))
    return pd.DataFrame({"prev_n": g["n"], "prev_n_aprobadas": g["aprob"], "prev_n_rechazadas": g["rech"],
                         "prev_media_credito": g["credito"], "prev_media_anualidad": g["anual"]}, index=g.index)


# ============================================================ Ensamblaje
def guardar_features(crudas: pd.DataFrame, construidas: pd.DataFrame, esc: dict) -> None:
    cfg.crear_carpetas()
    crudas.to_csv(cfg.ARCHIVO_FEATURES_CRUDAS)
    construidas.to_csv(cfg.ARCHIVO_FEATURES_SBS)
    cfg.ARCHIVO_ESCENARIOS.write_text(json.dumps(esc, indent=1, ensure_ascii=False), encoding="utf-8")


def cargar_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(crudas, construidas) con índice SK_ID_CURR."""
    for ruta in (cfg.ARCHIVO_FEATURES_CRUDAS, cfg.ARCHIVO_FEATURES_SBS):
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero el notebook 02.")
    return (pd.read_csv(cfg.ARCHIVO_FEATURES_CRUDAS, index_col=ID), pd.read_csv(cfg.ARCHIVO_FEATURES_SBS, index_col=ID))


def cargar_escenarios() -> dict:
    if not cfg.ARCHIVO_ESCENARIOS.exists():
        raise FileNotFoundError(f"No existe {cfg.ARCHIVO_ESCENARIOS}. Ejecuta primero el notebook 02.")
    return json.loads(cfg.ARCHIVO_ESCENARIOS.read_text(encoding="utf-8"))


def _por_bloques(nombre: str, usecols: list[str], ids, funcion, chunksize: int):
    return [funcion(b) for b in da.iterar_tabla(nombre, usecols=usecols, ids_curr=ids, chunksize=chunksize)]


def construir_variables(app: pd.DataFrame, chunksize: int = da.CHUNK) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construye los agregados crudos y las variables construidas, una fila por solicitud de `app`.

    Devuelve (crudas, construidas, auditoria); `auditoria` cuenta las filas usadas de cada tabla.
    """
    ids = app[ID].to_numpy()
    universo = pd.Index(ids, name=ID)
    auditoria = {}

    ratios = ratios_solicitud(app)

    bur = da.leer_tabla("bureau", usecols=COLS_BURO, ids_curr=ids)
    f_buro = features_buro(bur)
    auditoria["bureau"] = int((bur["DAYS_CREDIT"] <= 0).sum())
    mapa = bur.drop_duplicates("SK_ID_BUREAU").set_index("SK_ID_BUREAU")[ID]
    p_bal = [parciales_balance(b, mapa) for b in
             da.iterar_tabla("bureau_balance", usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
                             ids_bureau=mapa.index.to_numpy(), chunksize=chunksize)]
    c_bal = _combinar(p_bal, _SUMAS_BAL, _MAX_BAL)
    f_bal = features_balance(c_bal)
    auditoria["bureau_balance"] = int(c_bal["n"].sum()) if len(c_bal) else 0

    prev = da.leer_tabla("previous_application", usecols=COLS_PREVIAS, ids_curr=ids)
    f_prev = features_previas(prev)
    auditoria["previous_application"] = int((prev["DAYS_DECISION"] < 0).sum())

    c_cuotas = _combinar(_por_bloques("installments_payments", COLS_CUOTAS, ids, parciales_cuotas, chunksize),
                         _SUMAS_CUOTAS, _MAX_CUOTAS)
    f_cuotas = features_cuotas(c_cuotas)
    auditoria["installments_payments"] = int(c_cuotas["n_hist"].sum()) if len(c_cuotas) else 0

    c_pos = combinar_dpd(_por_bloques("pos_cash_balance", [ID, "MONTHS_BALANCE", "SK_DPD"], ids, parciales_dpd, chunksize))
    f_pos = features_pos(c_pos)
    auditoria["pos_cash_balance"] = int(c_pos["n"].sum()) if len(c_pos) else 0
    cols_tc = [ID, "MONTHS_BALANCE", "SK_DPD", *EXTRAS_TARJETA]
    c_tc = combinar_dpd(_por_bloques("credit_card_balance", cols_tc, ids,
                                     lambda b: parciales_dpd(b, EXTRAS_TARJETA), chunksize), EXTRAS_TARJETA)
    f_tc = features_tarjeta(c_tc)
    auditoria["credit_card_balance"] = int(c_tc["n"].sum()) if len(c_tc) else 0

    # Se junta todo sobre el universo de solicitudes
    todo = pd.concat([f.reindex(universo) for f in (ratios, f_buro, f_bal, f_prev, f_cuotas, f_pos, f_tc)], axis=1)
    for c in COLS_CONTEO:
        todo[c] = todo[c].fillna(0).astype("int64")

    for m in cfg.VENTANAS_MESES:                      # categoría SBS previa (Res. 11356)
        todo[f"cat_sbs_previa_{m}m"] = tramo_sbs(todo[f"max_atraso_cuotas_{m}m"])

    ingreso = app.set_index(ID)["AMT_INCOME_TOTAL"].reindex(universo)      # sobreendeudamiento con el buró (Res. 6941)
    todo["deuda_total_sobre_ingreso"] = dividir(
        app.set_index(ID)["AMT_CREDIT"].reindex(universo) + todo["_deuda_buro_activa"].fillna(0), ingreso)
    todo["cuota_total_sobre_ingreso"] = dividir(
        app.set_index(ID)["AMT_ANNUITY"].reindex(universo) + todo["_cuota_buro_activa"].fillna(0), ingreso)

    return todo[list(NOMBRES_CRUDAS)].copy(), todo[list(NOMBRES_CONSTRUIDAS)].copy(), auditoria
