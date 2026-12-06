"""Parámetros y rutas del pipeline. Todo lo que decide el diseño vive aquí, en un solo lugar."""
from __future__ import annotations

import os
import sys
from importlib import metadata
from pathlib import Path

# --- Diseño del estudio
SEMILLA = 42                 # misma semilla en la partición y en todos los modelos
K_FOLDS = 5                  # validación cruzada sobre el 80 % de entrenamiento
PROP_PRUEBA = 0.20           # 20 % de prueba: se usa una sola vez
RECALL_OBJETIVO = 0.70       # el umbral debe detectar al menos el 70 % de los morosos
ESCENARIOS = ("A", "B")      # A: con historial y buró; B: solo la solicitud (inmobiliaria)
MODELOS = ("regresion_logistica", "random_forest", "xgboost", "lightgbm")

VARIABLES_EXCLUIDAS = ("CODE_GENDER",)                                    # el género no se usa para predecir
PATRONES_SOLO_A = ("EXT_SOURCE_", "AMT_REQ_CREDIT_BUREAU_", "_SOCIAL_CIRCLE")   # datos de terceros: solo en A

# Res. SBS 11356-2008, créditos de consumo: (categoría, días de atraso hasta)
TRAMOS_SBS_CONSUMO = (("Normal", 8), ("CPP", 30), ("Deficiente", 60), ("Dudoso", 120), ("Perdida", None))

# --- Variables construidas
DIAS_POR_MES = 30.4375                 # 365,25 / 12
VENTANAS_MESES = (6, 12)
DIAS_CUOTA_INCUMPLIDA = 8              # cuota incumplida = atraso mayor a 8 días
MIN_CUOTAS_ART_1561 = 3                # art. 1561 del Código Civil: tres cuotas incumplidas
# STATUS de bureau_balance -> categoría SBS (0 Normal, 1 CPP, 2 Deficiente, 3 Dudoso, 4 Pérdida)
MAPA_STATUS_BURO = {"0": 0, "C": 0, "X": 0, "1": 1, "2": 2, "3": 3, "4": 3, "5": 4}

# --- Modelos (parámetros fijos e iguales de criterio; solo el ganador se afina)
N_JOBS = -1
TASA_ALERTA_ABLACION = 0.30            # recall al marcar el 30 % de mayor riesgo
N_SHAP_POR_FOLD = 3000                 # filas por fold para calcular SHAP
FOLDS_MIN_GANADOR = 4                  # el mejor gana si supera a cada otro en 4 de 5 folds
N_CONFIG_BUSQUEDA = 20                 # configuraciones aleatorias para afinar al ganador
PARAMS_LIGHTGBM = dict(
    n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
    random_state=SEMILLA, deterministic=True, force_row_wise=True, verbose=-1,
)
PARAMS_REG_LOGISTICA = dict(C=0.1, max_iter=500, solver="lbfgs")
WINSOR_INFERIOR, WINSOR_SUPERIOR = 0.01, 0.99
PARAMS_RANDOM_FOREST = dict(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=N_JOBS, random_state=SEMILLA)
PARAMS_XGBOOST = dict(
    n_estimators=400, learning_rate=0.05, max_depth=6, min_child_weight=10,
    subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0,
    tree_method="hist", enable_categorical=True, eval_metric="auc",
    n_jobs=N_JOBS, random_state=SEMILLA, verbosity=0,
)
NOMBRE_MODELO = {"xgboost": "XGBoost", "lightgbm": "LightGBM",
                 "regresion_logistica": "Regresión logística", "random_forest": "Random Forest"}

# --- Rutas (los CSV de Home Credit van en datos_crudos/ o en la carpeta que indique TESIS_DATOS)
RAIZ = Path(__file__).resolve().parents[1]
_DATOS_EN_REPO = RAIZ / "datos_crudos"
_DATOS_TESIS = RAIZ.parent / "FUENTES INFORMACION" / "Algoritmo" / "Dataset"
_CARPETA_DATOS = _DATOS_EN_REPO if (_DATOS_EN_REPO / "application_train.csv").exists() else _DATOS_TESIS
DATOS_CRUDOS = Path(os.environ.get("TESIS_DATOS", _CARPETA_DATOS))

ARTEFACTOS = RAIZ / "artefactos"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"
TABLAS = RESULTADOS / "tablas"
ARCHIVO_SPLIT = ARTEFACTOS / "split.csv"
ARCHIVO_TIPOS = ARTEFACTOS / "tipos_columnas.json"
ARCHIVO_ESCENARIOS = ARTEFACTOS / "escenarios.json"
ARCHIVO_FEATURES_CRUDAS = ARTEFACTOS / "features_crudas.csv"
ARCHIVO_FEATURES_SBS = ARTEFACTOS / "features_sbs.csv"
CANDADO_PRUEBA = ARTEFACTOS / "prueba_ejecutada.lock"

TABLAS_CRUDAS = {
    "application_train": "application_train.csv", "application_test": "application_test.csv",
    "bureau": "bureau.csv", "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv", "installments_payments": "installments_payments.csv",
    "credit_card_balance": "credit_card_balance.csv", "pos_cash_balance": "POS_CASH_balance.csv",
}
ID_SOLICITUD = "SK_ID_CURR"
OBJETIVO = "TARGET"

# Cifras del dataset original, para comprobar que se leyó completo
CONTEOS_ESPERADOS = {
    "application_train": 307_511, "application_test": 48_744, "bureau": 1_716_428,
    "bureau_balance": 27_299_925, "previous_application": 1_670_214,
    "installments_payments": 13_605_401, "credit_card_balance": 3_840_312, "pos_cash_balance": 10_001_358,
}
POSITIVOS_ESPERADOS = 24_825           # TARGET = 1 (8,07 %)


def crear_carpetas() -> None:
    for carpeta in (ARTEFACTOS, FIGURAS, TABLAS):
        carpeta.mkdir(parents=True, exist_ok=True)


def mostrar_entorno() -> dict:
    """Versiones de Python y de las librerías, para dejar constancia al inicio de cada notebook."""
    paquetes = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "xgboost", "lightgbm", "joblib")
    versiones = {p: metadata.version(p) for p in paquetes}
    return {"python": sys.version.split()[0], "semilla": SEMILLA, "datos_crudos": str(DATOS_CRUDOS), "versiones": versiones}
