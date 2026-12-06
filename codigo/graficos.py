"""Figuras y tablas de salida, con seaborn y la paleta SBS. Las figuras no llevan título: la leyenda va en Word."""
from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import config as cfg
from metricas import fmt

# --- Paleta SBS
AZUL = "#082566"             # lo propuesto, la clase morosa
GRIS_OSCURO = "#53515A"      # texto y ejes
GRIS_AZULADO = "#858B9B"     # referencias
GRIS = "#AFBBBC"             # solo rejillas
BLANCO = "#FFFFFF"
TURQUESA = "#01C4B3"         # solo como relleno, con borde azul oscuro
AZUL_OSCURO = "#001E6B"
COLOR_MODELO = {"xgboost": AZUL, "lightgbm": AZUL, "regresion_logistica": GRIS_OSCURO, "random_forest": GRIS_AZULADO}
MARCADOR_MODELO = {"xgboost": "o", "lightgbm": "s", "regresion_logistica": "^", "random_forest": "D"}
TONOS_MATRIZ = (0.0, 0.20, 0.70, 1.0)     # matriz de confusión: 4 tonos de azul según el % de la fila
CORTES_MATRIZ = (0.05, 0.30, 0.70)
PIE_FUENTE = "Fuente: Home Credit Default Risk. Elaboración propia."
_TITULO_ESCENARIO = {"A": "Escenario A (completo)", "B": "Escenario B (inmobiliaria)"}


def estilo_sbs() -> None:
    """Aplica el tema de seaborn con los colores SBS. Se llama una vez por notebook."""
    sns.set_theme(style="white", rc={
        "figure.dpi": 110, "savefig.dpi": 300, "figure.facecolor": BLANCO, "axes.facecolor": BLANCO,
        "axes.edgecolor": GRIS_OSCURO, "axes.labelcolor": GRIS_OSCURO, "xtick.color": GRIS_OSCURO,
        "ytick.color": GRIS_OSCURO, "text.color": GRIS_OSCURO, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRIS, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False})


def guardar_figura(fig, id_figura: str, nombre: str) -> str:
    cfg.crear_carpetas()
    ruta = cfg.FIGURAS / f"{id_figura}_{nombre}.png"
    fig.savefig(ruta, dpi=300, bbox_inches="tight", facecolor=BLANCO)
    return str(ruta)


def guardar_tabla(df: pd.DataFrame, id_tabla: str, nombre: str, index: bool = False) -> str:
    """CSV con UTF-8 y BOM, para abrirlo bien en Excel."""
    cfg.crear_carpetas()
    ruta = cfg.TABLAS / f"{id_tabla}_{nombre}.csv"
    df.to_csv(ruta, index=index, encoding="utf-8-sig")
    return str(ruta)


def mezclar_con_blanco(hex_color: str, proporcion: float) -> str:
    """Mezcla el color con blanco: 0 -> blanco, 1 -> el color."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return "#" + "".join(f"{round(((1 - proporcion) + c * proporcion) * 255):02x}" for c in (r, g, b))


def _pie(fig, texto: str = PIE_FUENTE) -> None:
    fig.text(0.01, 0.005, texto, fontsize=8, color=GRIS_OSCURO, ha="left", va="bottom")


def _etiquetar(ax, contenedor, labels, tam: float = 8, padding: float = 2):
    """Rotula las barras con fondo blanco, para que una línea de referencia no cruce el texto."""
    textos = ax.bar_label(contenedor, labels=labels, padding=padding, fontsize=tam, color=GRIS_OSCURO)
    for t in textos:
        t.set_bbox(dict(fc="white", ec="none", pad=0.8, alpha=0.9))
    return textos


def _linea_referencia(ax, valor: float, etiqueta: str, horizontal: bool = True) -> None:
    kw = dict(color=GRIS_OSCURO, ls="--", lw=1)
    (ax.axhline if horizontal else ax.axvline)(valor, **kw)
    if horizontal and etiqueta:
        ax.annotate(etiqueta, xy=(1, valor), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8, color=GRIS_OSCURO,
                    bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))


# --------------------------------------------------------------------------------------
# F4-1. Distribución de TARGET
def fig_target(n0: int, n1: int):
    n = n0 + n1
    etiquetas = ["TARGET = 0\n(sin dificultad de pago)", "TARGET = 1\n(con dificultad de pago)"]
    df = pd.DataFrame({"clase": etiquetas, "solicitudes": [n0, n1]})
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sns.barplot(data=df, x="clase", y="solicitudes", color=GRIS_AZULADO, width=0.55, saturation=1, ax=ax)
    ax.patches[1].set_facecolor(AZUL)          # la clase de interés (morosa) en azul
    ax.bar_label(ax.containers[0], labels=[f"{fmt(v)}\n({v / n:.2%})" for v in (n0, n1)], padding=3,
                 fontsize=10, color=GRIS_OSCURO)
    ax.set_xlabel("")
    ax.set_ylabel("Solicitudes")
    ax.set_ylim(0, n0 * 1.22)
    ax.yaxis.set_major_formatter(lambda x, p: fmt(x))
    ax.text(0.97, 0.92, f"Un modelo que declare «sin dificultad» a todos acierta {n0 / n:.2%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=GRIS_OSCURO,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRIS_AZULADO))
    _pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def fig_nulos_por_grupo(tabla: pd.DataFrame):
    t = tabla.sort_values("pct_medio", ascending=False).reset_index(drop=True).copy()   # mayor arriba
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    sns.barplot(data=t, y="grupo", x="pct_medio", color=GRIS_AZULADO, saturation=1, ax=ax)
    for barra, valor in zip(ax.patches, t["pct_medio"]):
        if valor > 50:
            barra.set_facecolor(AZUL)               # grupos con más de la mitad de nulos
    _etiquetar(ax, ax.containers[0],
               [f"{v:.0f} %  ({int(n)} col.)" for v, n in zip(t["pct_medio"], t["n_columnas"])], tam=8.5, padding=3)
    _linea_referencia(ax, 50, "50 %", horizontal=False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% medio de solicitudes con valor faltante en las columnas del grupo")
    ax.set_ylabel("")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AZUL, label="Más de 50 % de nulos (promedio del grupo)"),
                       Patch(color=GRIS_AZULADO, label="50 % o menos")], loc="center right", fontsize=8.5)
    _pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def fig_centinela(info: dict):
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    sns.histplot(x=info["anios_validos"], bins=50, color=AZUL, edgecolor=BLANCO, alpha=1, ax=ax)
    ax.set_xlabel("Años de empleo (−DAYS_EMPLOYED / 365,25), solo valores válidos")
    ax.set_ylabel("Solicitudes")
    ax.yaxis.set_major_formatter(lambda x, p: fmt(x))
    texto = (f"Valor centinela 365243 días (≈ 1 000 años): {fmt(info['n_centinela'])} solicitudes "
             f"({info['pct_centinela']:.1%}).\nEl {info['pct_centinela_pensionistas']:.2%} corresponde a ingreso tipo «Pensioner»;\n"
             "se trata como dato ausente y no aparece en el gráfico.")
    ax.text(0.97, 0.95, texto, transform=ax.transAxes, ha="right", va="top", fontsize=8.8, color=GRIS_OSCURO,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=GRIS_AZULADO))
    _pie(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def fig_shap_top(paneles: list[tuple[str, pd.DataFrame]], top: int = 10):
    """Las `top` variables de mayor media del |SHAP| por escenario; las construidas en turquesa con borde."""
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, len(paneles), figsize=(7.6 * len(paneles), 5.3))
    axes = np.atleast_1d(axes)
    for ax, (titulo, t) in zip(axes, paneles):
        d = t.head(top).reset_index(drop=True)
        sns.barplot(data=d, y="variable", x="shap_medio", orient="h", color=GRIS_AZULADO, saturation=1, ax=ax)
        for barra, construida in zip(ax.patches, d["es_construida"]):
            if construida:
                barra.set_facecolor(TURQUESA)
                barra.set_edgecolor(AZUL_OSCURO)
                barra.set_linewidth(1.2)
        _etiquetar(ax, ax.containers[0], [f"{v:.3f}" for v in d["shap_medio"]], tam=8.3, padding=3)
        ax.set_title(titulo, fontsize=10.5)
        ax.set_xlabel("Media del |valor SHAP| (log-odds)")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=8.6)
        ax.set_xlim(0, d["shap_medio"].max() * 1.2)
    axes[-1].legend(handles=[Patch(facecolor=TURQUESA, edgecolor=AZUL_OSCURO, label="Variable construida (SBS)"),
                             Patch(facecolor=GRIS_AZULADO, label="Variable original o agregado crudo")],
                    loc="lower right", fontsize=8.5)
    _pie(fig, PIE_FUENTE + " LightGBM con Base + SBS; muestra de validación de cada fold (entrenamiento).")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def _orden_modelos(modelos) -> list[str]:
    return [m for m in cfg.MODELOS if m in set(modelos)]


def fig_comparacion_modelos(folds: pd.DataFrame):
    """AUC y KS por modelo (media y desviación entre folds), un panel por escenario."""
    from matplotlib.lines import Line2D
    orden = _orden_modelos(folds["modelo"])
    largo = folds.melt(id_vars=["escenario", "modelo", "fold"], value_vars=["auc", "ks"], var_name="metrica", value_name="valor")
    largo["Métrica"] = largo["metrica"].map({"auc": "AUC", "ks": "KS"})
    paleta = {m: COLOR_MODELO[m] for m in orden}
    marcadores = [MARCADOR_MODELO[m] for m in orden]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    for ax, esc in zip(axes, ("A", "B")):
        d = largo[largo["escenario"] == esc]
        sns.pointplot(data=d, x="Métrica", y="valor", hue="modelo", hue_order=orden, order=["AUC", "KS"], palette=paleta,
                      markers=marcadores, dodge=0.5, errorbar="sd", linestyle="none", capsize=0.12, ax=ax, legend=False)
        ax.set_title(_TITULO_ESCENARIO[esc], fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("Media ± desviación entre folds" if esc == "A" else "")
        ax.grid(axis="y", color=GRIS, lw=0.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(lambda v, p: f"{v:.2f}")
    fig.legend(handles=[Line2D([], [], marker=MARCADOR_MODELO[m], ls="", color=COLOR_MODELO[m], markersize=8,
                               label=cfg.NOMBRE_MODELO[m]) for m in orden],
               loc="lower right", ncol=len(orden), frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.0))
    _pie(fig, PIE_FUENTE + " Entrenamiento, 5 folds; parámetros fijos (Baseline).")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


def fig_categorias_sbs(tablas: dict, tasas_totales: dict):
    """Tasa de mora por categoría de riesgo (nombres Res. SBS 11356), entrenamiento (OOF) y prueba, con IC de Wilson al 95 %.

    `tablas`: {escenario: DataFrame con categoria, tasa_mora, ic_inf, ic_sup, n y conjunto}.
    """
    from evaluacion import ORDEN
    paleta = {"Entrenamiento (OOF)": GRIS_AZULADO, "Prueba (20 %)": AZUL}
    esc = list(tablas)
    fig, axes = plt.subplots(1, len(esc), figsize=(7.2 * len(esc), 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, esc):
        d = tablas[e]
        sns.barplot(data=d, x="categoria", y="tasa_mora", hue="conjunto", order=list(ORDEN), hue_order=list(paleta), palette=paleta,
                    saturation=1, errorbar=None, ax=ax)
        for cont, conj in zip(ax.containers, paleta):
            sub = d[d["conjunto"] == conj].set_index("categoria").reindex(list(ORDEN))
            for barra, (_, fila) in zip(cont, sub.iterrows()):
                x_ = barra.get_x() + barra.get_width() / 2
                ax.errorbar(x_, fila["tasa_mora"], yerr=[[fila["tasa_mora"] - fila["ic_inf"]], [fila["ic_sup"] - fila["tasa_mora"]]],
                            fmt="none", ecolor=GRIS_OSCURO, elinewidth=1.2, capsize=2.5, zorder=5)
            if conj == "Prueba (20 %)":     # la etiqueta va sobre el extremo de la barra de error, para que no la cruce
                for barra, (_, fila) in zip(cont, sub.iterrows()):
                    ax.annotate(f"{fila['tasa_mora']:.1%}", xy=(barra.get_x() + barra.get_width() / 2, fila["ic_sup"]), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom", fontsize=8.2, color=GRIS_OSCURO)
        ax.axhline(tasas_totales[e], color=GRIS_OSCURO, ls="--", lw=1)
        ax.annotate(f"Tasa total {tasas_totales[e]:.1%}", xy=(0, tasas_totales[e]), xycoords=("axes fraction", "data"), xytext=(4, 3),
                    textcoords="offset points", fontsize=8, color=GRIS_OSCURO, va="bottom")
        ax.set_title(_TITULO_ESCENARIO[e], fontsize=10.5)
        ax.set_xlabel("Categoría de riesgo (nombres de la Res. SBS 11356, consumo)")
        ax.set_ylabel("Tasa de mora" if ax is axes[0] else "")
        ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0%}")
        ax.grid(axis="y", color=GRIS, lw=0.6)
        ax.set_axisbelow(True)
        if ax is not axes[-1]:
            ax.get_legend().remove()
        else:
            ax.legend(loc="upper left", fontsize=8.8, title=None)
    _pie(fig, PIE_FUENTE + " Barra de error = intervalo de Wilson al 95 %. La categoría es relativa al puntaje, no equivale a los días de atraso de la norma.")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def graficar_matriz_confusion(mc: dict, ax=None, conjunto: str = ""):
    """Matriz de confusión: color por % de la fila (4 tonos), con el conteo y el % en cada celda."""
    conteos, pct = mc["conteos"], mc["pct_fila"]
    tonos = np.vectorize(lambda p: int(np.searchsorted(CORTES_MATRIZ, p, side="right")))(pct.to_numpy())
    cmap = ListedColormap([mezclar_con_blanco(AZUL, t) for t in TONOS_MATRIZ])
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(tonos, ax=ax, cmap=cmap, vmin=-0.5, vmax=3.5, cbar=False, linewidths=2, linecolor=BLANCO, square=True,
                xticklabels=list(pct.columns), yticklabels=list(pct.index))
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.5, f"{fmt(conteos.iat[i, j])}\n({pct.iat[i, j]:.1%} de la fila)", ha="center", va="center",
                    color=BLANCO if tonos[i, j] >= 2 else GRIS_OSCURO, fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", labelrotation=0, labelsize=8.5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8.5)
    ax.set_xlabel(f"Umbral = {mc['umbral']:.4f}; n = {fmt(mc['n'])}" + (f"; {conjunto}" if conjunto else ""), fontsize=8.5)
    return ax


def fig_matrices_finales(matrices: dict, nombres: dict, conjunto: str = "prueba (20 %)"):
    """Matriz de confusión del modelo final de cada escenario, con su umbral."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.6 * len(matrices), 5.0))
    axes = np.atleast_1d(axes)
    for ax, (esc, mc) in zip(axes, matrices.items()):
        graficar_matriz_confusion(mc, ax=ax, conjunto=conjunto)
        ax.set_title(f"{_TITULO_ESCENARIO[esc]}: {nombres[esc]}", fontsize=10)
        ax.set_xticklabels(["Pred.: no moroso", "Pred.: moroso"], fontsize=8.5)
        ax.set_yticklabels(["Real: no moroso", "Real: moroso"], fontsize=8.5, rotation=90, va="center")
    _pie(fig, PIE_FUENTE + " Umbral fijado con el recall mínimo objetivo sobre el OOF (no con la prueba).")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig
