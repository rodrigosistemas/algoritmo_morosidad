"""Pruebas de las reglas que no pueden fallar: partición, variables sin datos del futuro, métricas, umbral y candado."""
import numpy as np
import pandas as pd
import pytest

import config as cfg
import datos as da
import evaluacion as ev
import metricas as me
import modelos as mo
import variables as va

ID, Y = cfg.ID_SOLICITUD, cfg.OBJETIVO
NAN = np.nan


# ------------------------------------------------------------------ partición
def _app(n=2000, tasa=0.08):
    rng = np.random.default_rng(0)
    return pd.DataFrame({ID: np.arange(1, n + 1), Y: (rng.random(n) < tasa).astype(int)})


def test_particion_80_20_estratificada_y_sin_solapamiento():
    app = _app()
    split = da.crear_particion(app)
    res = da.verificar_particion(split, app)
    assert res["prueba"] == pytest.approx(0.2 * len(app), abs=1)
    assert split[ID].is_unique and (split.loc[split["particion"] == "prueba", "fold"] == 0).all()
    assert split.loc[split["particion"] == "entrenamiento", "fold"].between(1, cfg.K_FOLDS).all()


def test_particion_reproducible_con_la_misma_semilla():
    app = _app()
    pd.testing.assert_frame_equal(da.crear_particion(app), da.crear_particion(app))
    assert not da.crear_particion(app).equals(da.crear_particion(app, semilla=7))


def test_los_folds_rechazan_solicitudes_de_prueba():
    app = _app()
    split = da.crear_particion(app)
    with pytest.raises(ValueError):
        da.indices_folds(split, split[ID].to_numpy())


def test_cada_solicitud_valida_una_sola_vez():
    app = _app()
    split = da.crear_particion(app)
    ids = split.loc[split["particion"] == "entrenamiento", ID].to_numpy()
    validaciones = np.concatenate([va_ for _, va_ in da.indices_folds(split, ids)])
    assert sorted(validaciones) == list(range(len(ids)))


# ------------------------------------------------------------------ variables
@pytest.mark.parametrize("dias, esperado", [(-30, 0), (8, 0), (8.5, 1), (9, 1), (30, 1), (31, 2), (60, 2), (61, 3), (120, 3), (121, 4)])
def test_tramos_sbs_de_consumo_en_los_limites(dias, esperado):
    assert va.tramo_sbs([dias]).iloc[0] == esperado


def test_dividir_da_nulo_si_el_denominador_no_es_positivo():
    r = va.dividir(pd.Series([10.0, 10, 10]), pd.Series([2.0, 0, NAN]))
    assert r.iloc[0] == 5 and np.isnan(r.iloc[1]) and np.isnan(r.iloc[2])


def _cuotas():
    return pd.DataFrame({
        ID: [1] * 7, "DAYS_INSTALMENT": [-30, -60, -100, -400, -10, -200, 5],
        "DAYS_ENTRY_PAYMENT": [-30, -50, -40, -300, NAN, -190, 5],
        "AMT_INSTALMENT": [100.0, 200, 300, 400, 500, 600, 999], "AMT_PAYMENT": [100.0, 200, 300, 400, NAN, 600, 999],
    })


def _final(bloques):
    return va.features_cuotas(va._combinar([va.parciales_cuotas(b) for b in bloques], va._SUMAS_CUOTAS, va._MAX_CUOTAS))


def test_cuotas_del_cliente_de_referencia_calculadas_a_mano():
    f = _final([_cuotas()]).loc[1]
    assert f["cuotas_n"] == 6                                       # la cuota futura (DAYS_INSTALMENT = 5) no cuenta
    assert f["max_atraso_cuotas_hist"] == 100 and f["max_atraso_cuotas_12m"] == 60
    assert (f["n_cuotas_cpp_12m"], f["n_cuotas_deficiente_12m"], f["n_cuotas_dudoso_12m"]) == (3, 1, 0)
    assert f["pct_cuotas_atraso_12m"] == pytest.approx(4 / 5)
    assert f["n_cuotas_incumplidas_hist"] == 5 and f["flag_art1561_hist"] == 1


def test_una_cuota_futura_no_cambia_nada():
    pd.testing.assert_frame_equal(_final([_cuotas()]), _final([_cuotas().iloc[:-1]]))


def test_art_1561_pide_tres_cuotas_incumplidas_y_ocho_dias_no_cuentan():
    base = pd.DataFrame({ID: [7] * 4, "DAYS_INSTALMENT": [-10, -20, -30, -40], "AMT_INSTALMENT": 1.0, "AMT_PAYMENT": 1.0,
                         "DAYS_ENTRY_PAYMENT": [-10, -20, -30, -40]})
    assert _final([base]).loc[7, "flag_art1561_hist"] == 0
    tres = base.assign(DAYS_ENTRY_PAYMENT=[-1, -5, -30, -25])               # atrasos 9, 15, 0, 15: tres incumplidas
    assert _final([tres]).loc[7, ["n_cuotas_incumplidas_hist", "flag_art1561_hist"]].tolist() == [3, 1]
    ocho = base.assign(DAYS_ENTRY_PAYMENT=[-2, -12, -22, -32])              # atraso de 8 días: sigue en Normal
    assert _final([ocho]).loc[7, "n_cuotas_incumplidas_hist"] == 0


def test_combinar_por_bloques_da_lo_mismo_que_un_solo_bloque():
    otro = pd.DataFrame({ID: [2, 2, 1], "DAYS_INSTALMENT": [-5, -50, -20], "DAYS_ENTRY_PAYMENT": [-5, -10, -20],
                         "AMT_INSTALMENT": [10.0, 20, 30], "AMT_PAYMENT": [10.0, 20, 30]})
    todo = pd.concat([_cuotas(), otro], ignore_index=True)
    pd.testing.assert_frame_equal(_final([todo]).sort_index(), _final([todo.iloc[:4], todo.iloc[4:8], todo.iloc[8:]]).sort_index())


def test_buro_solo_usa_creditos_abiertos_antes_de_la_solicitud():
    b = pd.DataFrame({
        ID: [1, 1, 1, 1], "SK_ID_BUREAU": [10, 11, 12, 13], "CREDIT_ACTIVE": ["Active", "Active", "Closed", "Active"],
        "DAYS_CREDIT": [-100, -200, -300, 5], "CREDIT_DAY_OVERDUE": [0, 20, 0, 999],
        "AMT_CREDIT_MAX_OVERDUE": [NAN, 5.0, NAN, 1.0], "CNT_CREDIT_PROLONG": [0, 1, 0, 0],
        "AMT_CREDIT_SUM": [5000.0, 2000, 1000, 9999], "AMT_CREDIT_SUM_DEBT": [1000.0, -50, 0, 9999],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 10, 0, 0], "AMT_ANNUITY": [100.0, NAN, NAN, 50],
    })
    f = va.features_buro(b).loc[1]
    assert f["buro_n"] == 3 and f["n_acreedores_activos"] == 2          # el crédito con DAYS_CREDIT = 5 se excluye
    assert f["_deuda_buro_activa"] == pytest.approx(1000)               # la deuda negativa se lleva a 0
    assert f["n_creditos_buro_vencidos_8d"] == 1


def test_buro_balance_excluye_el_mes_cero_y_los_huerfanos():
    mapa = pd.Series({10: 1, 11: 1}, name=ID)
    b = pd.DataFrame({"SK_ID_BUREAU": [10, 10, 10, 11, 11, 99], "MONTHS_BALANCE": [-1, -2, -13, -5, 0, -1],
                      "STATUS": ["0", "2", "5", "1", "5", "5"]})
    f = va.features_balance(va._combinar([va.parciales_balance(b, mapa)], va._SUMAS_BAL, va._MAX_BAL)).loc[1]
    assert f["balance_n_meses"] == 4 and f["n_meses_buro_31mas_12m"] == 1 and f["max_estado_buro_12m"] == 2


def test_catalogo_tiene_23_construidas_y_b_usa_solo_3():
    assert len(va.NOMBRES_CRUDAS) == 25 and len(va.NOMBRES_CONSTRUIDAS) == 23
    assert set(va.NOMBRES_CONSTRUIDAS_B) == {"cuota_sobre_ingreso", "credito_sobre_ingreso", "prestamo_sobre_valor"}
    texto = " ".join(v.formula + v.origen for v in va.CATALOGO)
    assert not any(p in texto for p in ("DAYS_CREDIT_UPDATE", "DAYS_FIRST_DUE", "DAYS_LAST_DUE", "DAYS_TERMINATION"))


def test_escenario_b_no_tiene_datos_de_terceros_ni_el_genero():
    cols = [ID, Y, "CODE_GENDER", "AMT_INCOME_TOTAL", "EXT_SOURCE_1", "AMT_REQ_CREDIT_BUREAU_YEAR", "OBS_30_CNT_SOCIAL_CIRCLE", "DAYS_BIRTH"]
    e = va.escenarios(cols)
    assert set(e["B"]["base"]) == {"AMT_INCOME_TOTAL", "DAYS_BIRTH"} and set(e["B"]["base"]) <= set(e["A"]["base"])
    assert "CODE_GENDER" not in e["A"]["base"] and not (set(e["B"]["base"]) & set(va.NOMBRES_CRUDAS))


# ------------------------------------------------------------------ métricas y umbral
def test_metricas_en_el_umbral_calculadas_a_mano():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.1, 0.1, 0.1, 0.1]
    m = me.metricas_umbral(y, s, 0.5)                                    # marca 0.9, 0.8 y 0.7
    assert (m["vp"], m["fp"], m["fn"], m["vn"]) == (2, 1, 2, 5)
    assert m["recall"] == 0.5 and m["precision"] == pytest.approx(2 / 3) and m["especificidad"] == pytest.approx(5 / 6)
    assert m["tasa_alerta"] == 0.3


def test_el_umbral_alcanza_el_recall_objetivo_con_el_menor_numero_de_alertas():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.3, 0.1, 0.1, 0.1, 0.1])
    u = me.elegir_umbral(y, s, 0.75)
    assert u == 0.4 and me.metricas_umbral(y, s, u)["recall"] >= 0.75
    assert me.metricas_umbral(y, s, np.nextafter(u, 1))["recall"] < 0.75


def test_matriz_de_confusion_suma_todas_las_solicitudes():
    y = [1, 0, 1, 0, 0]
    mc = me.matriz_confusion(y, [0.9, 0.8, 0.1, 0.2, 0.3], 0.5)
    assert mc["conteos"].to_numpy().tolist() == [[2, 1], [1, 1]] and mc["n"] == 5
    assert mc["pct_fila"].iloc[1].tolist() == [0.5, 0.5]


# ------------------------------------------------------------------ selección y categorías
def _folds(auc_por_modelo):
    filas = [{"escenario": "A", "modelo": m, "fold": k + 1, "auc": a, "ks": a - 0.3, "pr_auc": a - 0.5, "recall_alerta": a - 0.2}
             for m, aucs in auc_por_modelo.items() for k, a in enumerate(aucs)]
    return pd.DataFrame(filas)


def test_gana_el_mejor_auc_si_supera_a_los_demas_en_4_de_5_folds():
    f = _folds({"lightgbm": [0.78, 0.78, 0.78, 0.78, 0.78], "xgboost": [0.77] * 5})
    assert mo.seleccionar_ganador(f, "A")["ganador"] == "lightgbm"


def test_con_empate_tecnico_desempata_por_ks():
    f = _folds({"lightgbm": [0.78, 0.76, 0.78, 0.76, 0.78], "xgboost": [0.77, 0.77, 0.77, 0.77, 0.7699]})
    f.loc[(f["modelo"] == "xgboost"), "ks"] += 0.5
    d = mo.seleccionar_ganador(f, "A")
    assert d["empate_tecnico"] and d["ganador"] == "xgboost"


def test_cortes_de_categoria_son_crecientes_y_el_primero_es_el_umbral():
    s = np.random.default_rng(1).random(1000)
    cortes = ev.cortes_por_categoria(s, 0.7)
    assert cortes[0] == 0.7 and cortes == sorted(cortes)
    cat = ev.asignar_categoria([0.1, 0.7, 0.99], cortes)
    assert list(cat.astype(str)) == ["Normal", "CPP", "Pérdida"]


def test_wilson_contiene_la_proporcion_observada():
    lo, hi = ev.wilson(30, 1000)
    assert lo < 0.03 < hi and 0 <= lo and hi <= 1


# ------------------------------------------------------------------ candado de la prueba
def test_con_candado_no_se_vuelve_a_puntuar(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "ARTEFACTOS", tmp_path)
    split = pd.DataFrame({ID: [1, 2, 3], "particion": ["entrenamiento", "prueba", "prueba"]})
    app_test = pd.DataFrame({ID: [2, 3], Y: [0, 1]})
    for e in cfg.ESCENARIOS:
        pd.DataFrame({ID: [2, 3], Y: [0, 1], "score": [0.1, 0.9]}).to_csv(ev.ruta_prediccion(e), index=False)
    cfg.CANDADO_PRUEBA.write_text("{}")
    pred = ev.puntuar_prueba_una_vez(app_test, None, None, split, log=lambda *_: None)
    assert set(pred) == {"A", "B"} and pred["A"]["score"].tolist() == [0.1, 0.9]


def test_la_prueba_rechaza_solicitudes_que_no_son_de_prueba(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "ARTEFACTOS", tmp_path)
    split = pd.DataFrame({ID: [1, 2, 3], "particion": ["entrenamiento", "prueba", "prueba"]})
    with pytest.raises(ValueError):
        ev.puntuar_prueba_una_vez(pd.DataFrame({ID: [1, 2], Y: [0, 1]}), None, None, split)


def test_el_entrenamiento_rechaza_solicitudes_de_prueba():
    split = pd.DataFrame({ID: [1, 2], "particion": ["entrenamiento", "prueba"], "fold": [1, 0]})
    with pytest.raises(ValueError):
        mo.preparar_entrenamiento(pd.DataFrame({ID: [1, 2], Y: [0, 1]}), split)


def test_el_valor_centinela_de_days_employed_pasa_a_nulo():
    app = pd.DataFrame({ID: [1, 2], "DAYS_EMPLOYED": [365243, -500]})
    assert np.isnan(mo.preparar_aplicacion(app)["DAYS_EMPLOYED"].iloc[0]) and mo.preparar_aplicacion(app)["DAYS_EMPLOYED"].iloc[1] == -500
