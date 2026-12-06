from pathlib import Path
from math import ceil, log10
import pandas as pd
import numpy as np
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLUMNAS = [
    "Nua", "Campus", "edad", "sexo", "fisicos", "digitales",
    "mediateca", "colecciones_especiales", "modulo_servicios", "espacios_comunes"
]

ETIQUETAS = {
    "Campus": "Campus",
    "sexo": "Sexo",
    "edad": "Edad",
    "fisicos": "Materiales físicos",
    "digitales": "Materiales digitales",
    "mediateca": "Mediateca",
    "colecciones_especiales": "Colecciones especiales",
    "modulo_servicios": "Módulo de servicios",
    "espacios_comunes": "Espacios comunes",
}

PINTA = "#1f3a5f"
PINTA2 = "#2d5488"
ESCALA = "Blues"


# ---------------------------------------------------------
# CARGA Y LIMPIEZA
# ---------------------------------------------------------
def cargar_y_limpiar(ruta_o_stream):
    # pd.read_excel acepta tanto un Path/str como un objeto BytesIO
    df = pd.read_excel(ruta_o_stream, header=9, usecols="A:J")
    
    df.columns = COLUMNAS
    df = df.dropna(how="all")

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["Nua", "Campus", "edad", "sexo"])

    valido = (
        df["Campus"].isin([1, 2, 3]) &
        df["edad"].between(18, 30) &
        df["sexo"].isin([1, 2]) &
        df["fisicos"].between(1, 10) &
        df["digitales"].between(1, 10) &
        df["mediateca"].between(1, 5) &
        df["colecciones_especiales"].between(1, 5) &
        df["modulo_servicios"].between(1, 5) &
        df["espacios_comunes"].between(1, 5)
    )
    df = df[valido].copy()
    df = df.drop_duplicates()

    df["Campus"] = df["Campus"].map({1: "Campus 1", 2: "Campus 2", 3: "Campus 3"})
    df["sexo"] = df["sexo"].map({1: "Femenino", 2: "Masculino"})
    
    return df


# ---------------------------------------------------------
# DESCRIPTIVOS
# ---------------------------------------------------------
def descriptivos(df):
    cols = ["edad", "fisicos", "digitales"]
    out = df[cols].agg(["count", "mean", "median", "std", "var", "min", "max"]).T
    out["CV_%"] = out["std"] / out["mean"] * 100
    out["Q1"] = df[cols].quantile(0.25)
    out["Q3"] = df[cols].quantile(0.75)
    out["IQR"] = out["Q3"] - out["Q1"]
    out = out.round(2)
    out.index = [ETIQUETAS.get(i, i) for i in out.index]
    return out.reset_index().rename(columns={"index": "Variable"})


def descriptivos_ordinales(df):
    cols = ["mediateca", "colecciones_especiales", "modulo_servicios", "espacios_comunes"]
    filas = []
    for c in cols:
        filas.append({
            "Variable": ETIQUETAS[c],
            "n": int(df[c].count()),
            "Mediana": float(df[c].median()),
            "Moda": float(df[c].mode().iloc[0]),
            "Q1": float(df[c].quantile(0.25)),
            "Q3": float(df[c].quantile(0.75)),
            "IQR": float(df[c].quantile(0.75) - df[c].quantile(0.25)),
        })
    return pd.DataFrame(filas).round(2)


# ---------------------------------------------------------
# FRECUENCIAS
# ---------------------------------------------------------
def frecuencias(df, col):
    t = df[col].value_counts(dropna=False).sort_index().to_frame("Frecuencia")
    t["Porcentaje"] = (t["Frecuencia"] / len(df) * 100).round(1)
    return t.reset_index().rename(columns={col: "Categoría"})


# ---------------------------------------------------------
# INTERVALOS DE STURGES
# ---------------------------------------------------------
def tabla_sturges(df, col):
    datos = df[col].dropna()
    n = len(datos)
    if n == 0:
        return pd.DataFrame()

    k = ceil(1 + 3.322 * log10(n))
    rango = datos.max() - datos.min()
    amplitud = ceil(rango / k) if rango > 0 else 1

    li = datos.min()
    intervalos = []
    for _ in range(k):
        ls = li + amplitud
        intervalos.append((li, ls))
        li = ls

    filas = []
    acumulada = 0
    for i, (li, ls) in enumerate(intervalos):
        if i == len(intervalos) - 1:
            f = int(((datos >= li) & (datos <= ls)).sum())
        else:
            f = int(((datos >= li) & (datos < ls)).sum())
        acumulada += f
        xi = (li + ls) / 2
        filas.append({
            "Li": li,
            "Ls": ls,
            "Xi": xi,
            "f": f,
            "F": acumulada,
            "fr": round(f / n, 4),
            "Fra": round(acumulada / n, 4),
        })

    return pd.DataFrame(filas)


# ---------------------------------------------------------
# ATÍPICOS
# ---------------------------------------------------------
def detectar_atipicos(df, col):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    li = q1 - 1.5 * iqr
    ls = q3 + 1.5 * iqr
    out = df[(df[col] < li) | (df[col] > ls)]
    return {
        "Q1": round(float(q1), 2),
        "Q3": round(float(q3), 2),
        "IQR": round(float(iqr), 2),
        "Limite inferior": round(float(li), 2),
        "Limite superior": round(float(ls), 2),
        "Cantidad atípicos": int(len(out)),
        "Porcentaje": round(len(out) / len(df) * 100, 2) if len(df) else 0,
    }


# ---------------------------------------------------------
# CORRELACIONES Y CHI-CUADRADO
# ---------------------------------------------------------
def correlaciones(df):
    num = df[["edad", "fisicos", "digitales"]].corr(method="pearson").round(2)
    num.index = [ETIQUETAS.get(i, i) for i in num.index]
    num.columns = [ETIQUETAS.get(c, c) for c in num.columns]

    ord_ = df[["mediateca", "colecciones_especiales",
               "modulo_servicios", "espacios_comunes"]].corr(method="spearman").round(2)
    ord_.index = [ETIQUETAS.get(i, i) for i in ord_.index]
    ord_.columns = [ETIQUETAS.get(c, c) for c in ord_.columns]
    return num, ord_


def chi_cuadrado(df):
    tabla = pd.crosstab(df["Campus"], df["sexo"])
    chi2, p, gl, esperados = stats.chi2_contingency(tabla)
    return {
        "chi2": round(float(chi2), 3),
        "p": round(float(p), 4),
        "gl": int(gl),
        "significativo": bool(p < 0.05),
        "tabla": tabla.reset_index(),
    }


# ---------------------------------------------------------
# GRÁFICOS PLOTLY
# ---------------------------------------------------------
def _html(fig):
    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={
        "displaylogo": False,
        "responsive": True,
    })


def grafico_campus(df):
    datos = df["Campus"].value_counts().sort_index()
    fig = px.bar(
        x=datos.index, y=datos.values,
        labels={"x": "Campus", "y": "Frecuencia"},
        title="Distribución por Campus",
        color=datos.index,
        color_discrete_sequence=px.colors.sequential.Blues_r,
        text=datos.values,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, template="plotly_white")
    return _html(fig)


def grafico_sexo(df):
    datos = df["sexo"].value_counts().sort_index()
    fig = px.pie(
        names=datos.index, values=datos.values,
        title="Distribución por Sexo",
        color=datos.index,
        color_discrete_sequence=px.colors.sequential.Blues_r,
        hole=0.35,
    )
    fig.update_traces(textinfo="label+percent+value")
    fig.update_layout(template="plotly_white")
    return _html(fig)


def grafico_edad_hist(df):
    fig = px.histogram(
        df, x="edad", nbins=13,
        title="Distribución de la Edad",
        color_discrete_sequence=[PINTA],
        marginal="box",
    )
    fig.update_layout(template="plotly_white", bargap=0.05,
                      xaxis_title="Edad (años)", yaxis_title="Frecuencia")
    return _html(fig)


def grafico_edad_sexo(df):
    fig = px.box(
        df, x="sexo", y="edad", color="sexo",
        points="outliers",
        title="Edad por Sexo",
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return _html(fig)


def grafico_digitales_campus(df):
    fig = px.box(
        df, x="Campus", y="digitales", color="Campus",
        points="outliers",
        title="Materiales digitales por Campus",
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return _html(fig)


def grafico_fisicos_digitales(df):
    fig = px.scatter(
        df, x="fisicos", y="digitales",
        color="Campus",
        title="Relación Materiales físicos vs digitales",
        opacity=0.65,
        color_discrete_sequence=px.colors.sequential.Blues_r,
        trendline="ols" if len(df) > 2 else None,
    )
    fig.update_layout(template="plotly_white")
    return _html(fig)


def grafico_correlacion(df):
    corr = df[["edad", "fisicos", "digitales",
               "mediateca", "colecciones_especiales",
               "modulo_servicios", "espacios_comunes"]].corr().round(2)
    corr.index = [ETIQUETAS.get(i, i) for i in corr.index]
    corr.columns = [ETIQUETAS.get(c, c) for c in corr.columns]

    fig = px.imshow(
        corr, text_auto=True, aspect="auto",
        color_continuous_scale=ESCALA,
        title="Matriz de Correlaciones",
        zmin=-1, zmax=1,
    )
    fig.update_layout(template="plotly_white")
    return _html(fig)


def grafico_areas(df):
    cols = ["mediateca", "colecciones_especiales", "modulo_servicios", "espacios_comunes"]
    datos = df[cols].melt(var_name="Área", value_name="Valor")
    datos["Área"] = datos["Área"].map(ETIQUETAS)

    fig = px.box(
        datos, x="Área", y="Valor", color="Área",
        points="outliers",
        title="Distribución de las áreas evaluadas (escala 1–5)",
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    fig.update_layout(template="plotly_white", showlegend=False,
                      yaxis_title="Valor", xaxis_title="")
    return _html(fig)


def grafico_sturges(df, col="edad"):
    tabla = tabla_sturges(df, col)
    if tabla.empty:
        return ""
    tabla["Intervalo"] = tabla.apply(lambda r: f"[{r['Li']:.0f}, {r['Ls']:.0f}]", axis=1)
    fig = px.bar(
        tabla, x="Intervalo", y="f",
        title=f"Distribución de frecuencias por intervalos - {ETIQUETAS.get(col, col)}",
        color_discrete_sequence=[PINTA],
        text="f",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(template="plotly_white", xaxis_title="Intervalo", yaxis_title="Frecuencia")
    return _html(fig)


def generar_graficos(df):
    return {
        "campus": grafico_campus(df),
        "sexo": grafico_sexo(df),
        "edad_hist": grafico_edad_hist(df),
        "edad_sexo": grafico_edad_sexo(df),
        "digitales_campus": grafico_digitales_campus(df),
        "fisicos_digitales": grafico_fisicos_digitales(df),
        "correlacion": grafico_correlacion(df),
        "areas": grafico_areas(df),
        "sturges_edad": grafico_sturges(df, "edad"),
    }


# ---------------------------------------------------------
# INTERPRETACIÓN AUTOMÁTICA
# ---------------------------------------------------------
def interpretar(df, desc, chi, atipicos_edad):
    media = df["edad"].mean()
    mediana = df["edad"].median()
    moda = df["edad"].mode().iloc[0]
    desv = df["edad"].std()

    if abs(media - mediana) < 1:
        forma = "aproximadamente simétrica"
    elif media > mediana:
        forma = "con sesgo positivo (cola hacia la derecha)"
    else:
        forma = "con sesgo negativo (cola hacia la izquierda)"

    campus_top = df["Campus"].value_counts().idxmax()
    campus_top_pct = df["Campus"].value_counts(normalize=True).max() * 100
    sexo_top = df["sexo"].value_counts().idxmax()
    sexo_top_pct = df["sexo"].value_counts(normalize=True).max() * 100

    if chi["significativo"]:
        conclusion_chi = (
            f"El chi-cuadrado = {chi['chi2']} con p = {chi['p']} indica una "
            "asociación estadísticamente significativa entre Campus y Sexo (α = 0,05)."
        )
    else:
        conclusion_chi = (
            f"El chi-cuadrado = {chi['chi2']} con p = {chi['p']} no muestra "
            "evidencia suficiente de asociación entre Campus y Sexo (α = 0,05)."
        )

    return {
        "edad": (
            f"La edad promedio es {media:.2f} años (DE = {desv:.2f}), "
            f"la mediana es {mediana:.2f} y la moda {moda:.0f}. "
            f"La distribución es {forma}."
        ),
        "campus": (
            f"El campus con mayor participación es {campus_top} "
            f"con {campus_top_pct:.1f} % de los registros."
        ),
        "sexo": (
            f"El sexo predominante es {sexo_top} "
            f"con {sexo_top_pct:.1f} % de los registros."
        ),
        "atipicos": (
            f"Para la edad se detectaron {atipicos_edad['Cantidad atípicos']} valores atípicos "
            f"({atipicos_edad['Porcentaje']:.2f} %), usando límites "
            f"[{atipicos_edad['Limite inferior']}, {atipicos_edad['Limite superior']}]."
        ),
        "chi": conclusion_chi,
        "general": (
            "El análisis es descriptivo y exploratorio. Los datos provienen de fórmulas "
            "aleatorias, por lo que no deben generalizarse a toda la población sin un "
            "muestreo probabilístico y un diccionario de códigos validado."
        ),
    }
