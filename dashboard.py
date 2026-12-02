# ============================================================
# DASHBOARD FINAL DE VULNERABILIDAD SOCIOECONÓMICA
# Random Forest + Contexto Crediticio + Mapa CDMX + Torneo HPC + Red Neuronal
# ============================================================

from pathlib import Path
import os
import json
import re
import unicodedata

import joblib
import numpy as np
import pandas as pd

from dash import Dash, html, dcc, Input, Output
from flask import Flask, send_from_directory
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


# ============================================================
# 1. RUTAS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CARPETA_MODELO = BASE_DIR / "optimizacion_umbral_contexto"

# Railway/GitHub: aceptar archivos tanto dentro de la carpeta original
# como directamente en la raíz del repositorio.
candidatos_modelo = [
    CARPETA_MODELO / "modelo_vulnerabilidad_FINAL.joblib",
    BASE_DIR / "modelo_vulnerabilidad_FINAL.joblib",
]
candidatos_predicciones = [
    CARPETA_MODELO / "predicciones_finales_2026.csv",
    BASE_DIR / "predicciones_finales_2026.csv",
]

ARCHIVO_MODELO = next((p for p in candidatos_modelo if p.exists()), candidatos_modelo[0])
ARCHIVO_PREDICCIONES = next((p for p in candidatos_predicciones if p.exists()), candidatos_predicciones[0])

ARCHIVO_CONTEXTO = BASE_DIR / "base_contextual_credito_vivienda_2022_2025.xlsx"
ARCHIVO_BASE = BASE_DIR / "base_maestra_contexto_credito_vivienda_CDMX_2022_2026.csv"
ARCHIVO_GEOJSON = BASE_DIR / "alcaldias_cdmx.geojson"
ARCHIVO_TORNEO = BASE_DIR / "torneo_resultados_hpc.csv"

# Aceptar también el nombre que a veces guarda Windows/navegador.
if not ARCHIVO_GEOJSON.exists():
    alternativa = BASE_DIR / "alcaldias_cdmx.geojson.json"
    if alternativa.exists():
        ARCHIVO_GEOJSON = alternativa

for archivo in [ARCHIVO_PREDICCIONES, ARCHIVO_GEOJSON]:
    if not archivo.exists():
        raise FileNotFoundError(f"\nNo se encontró:\n{archivo}\n")


# ============================================================
# 2. MODELO Y PREDICCIONES
# ============================================================

# El modelo .joblib es opcional en producción.
# El dashboard puede funcionar con las predicciones 2026 ya calculadas.
UMBRAL = 0.26
FEATURES = []
CATEGORICAS = []
NUMERICAS = []
CONTEXTO_FEATURES = []
preprocesador = None
modelo_ml = None

if ARCHIVO_MODELO.exists():
    try:
        modelo_guardado = joblib.load(ARCHIVO_MODELO)
        preprocesador = modelo_guardado.get("preprocesador")
        modelo_ml = modelo_guardado.get("modelo")
        UMBRAL = float(modelo_guardado.get("umbral", 0.26))
        FEATURES = modelo_guardado.get("features", [])
        CATEGORICAS = modelo_guardado.get("categoricas", [])
        NUMERICAS = modelo_guardado.get("numericas", [])
        CONTEXTO_FEATURES = modelo_guardado.get("contexto_credito", [])
        print("\nMODELO CARGADO ✅")
    except Exception as error:
        print(f"AVISO: No se pudo cargar el modelo: {error}")
        print("El dashboard continuará usando las predicciones 2026.")
else:
    print("\nAVISO: modelo_vulnerabilidad_FINAL.joblib no está en el repositorio.")
    print("El dashboard continuará usando las predicciones 2026 y el umbral 0.26.")

predicciones = pd.read_csv(ARCHIVO_PREDICCIONES, low_memory=False)

# Resultados del torneo de algoritmos HPC.
# Si el CSV no está presente, el resto del dashboard sigue funcionando
# y la pestaña del torneo mostrará un aviso.
if ARCHIVO_TORNEO.exists():
    torneo_df = pd.read_csv(ARCHIVO_TORNEO, low_memory=False)
else:
    torneo_df = pd.DataFrame()
    print(f"AVISO: No se encontró el archivo del torneo: {ARCHIVO_TORNEO}")

print("\nDASHBOARD INICIALIZADO ✅")
print("Umbral:", UMBRAL)
print("Predicciones:", predicciones.shape)


def detectar_columna(dataframe, candidatos):
    for columna in candidatos:
        if columna in dataframe.columns:
            return columna
    return None


COL_PROB = detectar_columna(predicciones, ["probabilidad_vulnerabilidad", "probabilidad"])
COL_PRED = detectar_columna(predicciones, ["prediccion_vulnerabilidad", "prediccion"])
COL_REAL = detectar_columna(predicciones, ["target_real", "target_vulnerable"])

if COL_PROB is None or COL_PRED is None or COL_REAL is None:
    raise ValueError("No se encontraron las columnas de probabilidad/predicción/target.")

for columna in [
    "año", "mes", "acciones", "monto", "monto_promedio_accion_uma",
    "monto_por_accion", COL_PROB, COL_PRED, COL_REAL, *CONTEXTO_FEATURES
]:
    if columna in predicciones.columns:
        predicciones[columna] = pd.to_numeric(predicciones[columna], errors="coerce")

# ============================================================
# CORRECCIÓN CLAVE: REGENERAR LAS CLASIFICACIONES CON EL
# UMBRAL DEFINITIVO GUARDADO EN EL MODELO (0.26).
# El CSV original pudo haberse generado cuando se probó 0.22.
# ============================================================
predicciones[COL_PRED] = (
    predicciones[COL_PROB] >= UMBRAL
).astype(int)

print("Predicciones recalculadas con umbral definitivo:", UMBRAL)


def nivel_riesgo(probabilidad):
    if pd.isna(probabilidad):
        return "Sin dato"
    if probabilidad >= UMBRAL:
        return "Alto"
    if probabilidad >= UMBRAL / 2:
        return "Medio"
    return "Bajo"


predicciones["Nivel de riesgo"] = predicciones[COL_PROB].apply(nivel_riesgo)


# ============================================================
# 3. CONTEXTO CREDITICIO
# ============================================================

if ARCHIVO_CONTEXTO.exists():
    contexto = pd.read_excel(ARCHIVO_CONTEXTO, sheet_name="Contexto_2022_2025")

elif ARCHIVO_BASE.exists():
    base_contextual = pd.read_csv(ARCHIVO_BASE, low_memory=False)
    columnas_ctx = [c for c in base_contextual.columns if c.startswith("ctx_prev_")]
    registros = []

    for anio_objetivo in [2023, 2024, 2025, 2026]:
        temp = base_contextual[base_contextual["año"] == anio_objetivo]
        if temp.empty:
            continue
        fila = temp.iloc[0]
        registro = {"año": anio_objetivo - 1}
        for columna in columnas_ctx:
            registro[columna.replace("ctx_prev_", "")] = fila[columna]
        registros.append(registro)

    contexto = pd.DataFrame(registros)
else:
    contexto = pd.DataFrame()

if not contexto.empty:
    contexto["año"] = pd.to_numeric(contexto["año"], errors="coerce")
    for columna in contexto.columns:
        if columna != "año":
            contexto[columna] = pd.to_numeric(contexto[columna], errors="coerce")


def valor_contexto(columna, anio=None):
    if contexto.empty or columna not in contexto.columns:
        return np.nan

    if anio is not None:
        temp = contexto[contexto["año"] == anio]
        if temp.empty:
            return np.nan
        serie = temp[columna].dropna()
        return serie.iloc[0] if len(serie) else np.nan

    serie = contexto[columna].dropna()
    return serie.iloc[-1] if len(serie) else np.nan


# ============================================================
# 4. GEOJSON / MAPA
# ============================================================


def normalizar_alcaldia(texto):
    if pd.isna(texto):
        return ""

    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9 ]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    equivalencias = {
        "magdalena contreras": "la magdalena contreras",
        "cuajimalpa": "cuajimalpa de morelos",
        "gustavo a madero": "gustavo a madero",
        "alvaro obregon": "alvaro obregon",
        "benito juarez": "benito juarez",
        "cuauhtemoc": "cuauhtemoc",
        "tlahuac": "tlahuac",
    }

    return equivalencias.get(texto, texto)


predicciones["municipio_normalizado"] = predicciones["municipio"].apply(normalizar_alcaldia)

with open(ARCHIVO_GEOJSON, "r", encoding="utf-8") as archivo:
    geojson_cdmx = json.load(archivo)

if "features" not in geojson_cdmx or not geojson_cdmx["features"]:
    raise ValueError("El GeoJSON no contiene polígonos.")

propiedades = geojson_cdmx["features"][0]["properties"]
CAMPO_NOMBRE_GEOJSON = None

for candidato in ["NOMGEO", "nomgeo", "NOM_MUN", "nom_mun", "NOMBRE", "nombre", "ALCALDIA", "alcaldia"]:
    if candidato in propiedades:
        CAMPO_NOMBRE_GEOJSON = candidato
        break

if CAMPO_NOMBRE_GEOJSON is None:
    raise ValueError(f"No pude detectar el nombre de alcaldía. Campos: {list(propiedades.keys())}")

for feature in geojson_cdmx["features"]:
    nombre = feature["properties"].get(CAMPO_NOMBRE_GEOJSON, "")
    feature["properties"]["nombre_normalizado"] = normalizar_alcaldia(nombre)

riesgo_municipal_global = (
    predicciones.groupby("municipio", as_index=False)
    .agg(porcentaje=(COL_PRED, "mean"))
)
maximo_mapa = riesgo_municipal_global["porcentaje"].max() * 100
LIMITE_COLOR_MAPA = max(10, min(100, np.ceil(maximo_mapa / 5) * 5))


# ============================================================
# 5. FUNCIONES AUXILIARES / ESTILOS
# ============================================================

FONDO = "#faf8ff"
FONDO_SECUNDARIO = "#f4efff"
CARD_COLOR = "#ffffff"
CARD_COLOR_2 = "#f7f3ff"
BORDE = "#d9cff2"
TEXTO = "#26223f"
TEXTO_SECUNDARIO = "#706a84"
VERDE = "#7c4ce5"
VERDE_CLARO = "#9a78ee"

CARD = {
    "background": f"linear-gradient(180deg, {CARD_COLOR}, {CARD_COLOR_2})",
    "padding": "18px",
    "borderRadius": "18px",
    "textAlign": "center",
    "border": f"1px solid {BORDE}",
    "boxShadow": "0 12px 30px rgba(79,55,130,0.07)",
    "color": TEXTO,
}

GRAPH_CARD = {
    "backgroundColor": CARD_COLOR,
    "padding": "10px",
    "borderRadius": "18px",
    "border": f"1px solid {BORDE}",
    "boxShadow": "0 12px 30px rgba(79,55,130,0.06)",
    "color": TEXTO,
}

DROPDOWN_STYLE = {
    "color": TEXTO,
    "backgroundColor": CARD_COLOR,
    "borderRadius": "9px",
}

INPUT_STYLE = {
    "width": "100%",
    "padding": "11px",
    "borderRadius": "7px",
    "border": f"1px solid {BORDE}",
    "backgroundColor": CARD_COLOR,
    "color": TEXTO,
    "boxSizing": "border-box",
}


def opciones_dropdown(dataframe, columna, todos=True):
    if columna not in dataframe.columns:
        return []
    valores = dataframe[columna].dropna().unique().tolist()
    try:
        valores = sorted(valores)
    except TypeError:
        valores = sorted(valores, key=str)

    opciones = [{"label": "Todos", "value": "Todos"}] if todos else []
    opciones += [{"label": str(v), "value": v} for v in valores]
    return opciones


def primer_valor(dataframe, columna):
    opciones = opciones_dropdown(dataframe, columna, todos=False)
    return opciones[0]["value"] if opciones else None


def mediana_columna(columna, default=0):
    if columna not in predicciones.columns:
        return default
    valor = pd.to_numeric(predicciones[columna], errors="coerce").median()
    return default if pd.isna(valor) else float(valor)


def formato_numero(valor):
    if pd.isna(valor):
        return "0"
    valor = float(valor)
    if abs(valor) >= 1_000_000_000:
        return f"{valor / 1_000_000_000:.2f} mil M"
    if abs(valor) >= 1_000_000:
        return f"{valor / 1_000_000:.2f} M"
    if abs(valor) >= 1_000:
        return f"{valor / 1_000:.1f} mil"
    return f"{valor:,.0f}"


def nombre_corto(texto, limite=36):
    texto = str(texto)
    return texto if len(texto) <= limite else texto[:limite] + "..."


def estilo_figura(figura, altura=430):
    figura.update_layout(
        template="plotly_white",
        height=altura,
        paper_bgcolor=CARD_COLOR,
        plot_bgcolor=CARD_COLOR,
        font={"color": TEXTO},
        margin={"l": 60, "r": 30, "t": 65, "b": 55},
        legend_title_text="",
        colorway=[VERDE, "#a98bf2", "#c6b4f4", "#f0b46b", "#df7c88"],
    )
    figura.update_xaxes(
        gridcolor="rgba(124,76,229,0.10)",
        zerolinecolor="rgba(124,76,229,0.18)",
        linecolor="rgba(38,34,63,0.22)",
    )
    figura.update_yaxes(
        gridcolor="rgba(124,76,229,0.08)",
        zerolinecolor="rgba(124,76,229,0.18)",
        linecolor="rgba(38,34,63,0.22)",
    )
    return figura


def figura_vacia(titulo, mensaje="Sin datos disponibles"):
    fig = go.Figure()
    fig.add_annotation(
        text=mensaje, x=0.5, y=0.5, showarrow=False,
        font={"size": 17, "color": TEXTO_SECUNDARIO}
    )
    fig.update_layout(
        title=titulo,
        template="plotly_white",
        paper_bgcolor=CARD_COLOR,
        plot_bgcolor=CARD_COLOR,
        font={"color": TEXTO},
        height=420,
    )
    return fig



# ============================================================
# TORNEO DE ALGORITMOS HPC
# ============================================================

NOMBRES_TORNEO = {
    "Logistic Regression (Baseline)": "Logistic Regression",
    "Random Forest (Secuencial)": "Random Forest secuencial",
    "Random Forest (HPC Paralelo)": "Random Forest HPC",
    "Extra Trees (HPC Paralelo)": "Extra Trees HPC",
    "HistGradientBoosting (HPC)": "HistGradientBoosting HPC",
}


def preparar_torneo(dataframe):
    if dataframe.empty:
        return dataframe.copy()

    df = dataframe.copy()

    numericas_torneo = [
        "AUC_ROC",
        "Recall",
        "Precision",
        "F1_Score",
        "Tiempo_Train_s",
        "Tiempo_Inf_s",
        "Throughput_reg_s",
        "RAM_Pico_MB",
        "Speedup_vs_Seq",
        "Eficiencia_Paralela_pct",
    ]

    for columna in numericas_torneo:
        if columna in df.columns:
            df[columna] = pd.to_numeric(df[columna], errors="coerce")

    df["Modelo"] = df["Algoritmo"].map(NOMBRES_TORNEO).fillna(df["Algoritmo"])
    return df


torneo_df = preparar_torneo(torneo_df)


def crear_figuras_torneo():
    if torneo_df.empty:
        vacia = figura_vacia(
            "Torneo de algoritmos",
            "Coloca torneo_resultados_hpc.csv junto a dashboard.py para visualizar los resultados.",
        )
        return vacia, vacia, vacia, vacia

    # 1. Rendimiento predictivo: AUC-ROC vs F1.
    fig_metricas = go.Figure()
    fig_metricas.add_trace(
        go.Bar(
            x=torneo_df["Modelo"],
            y=torneo_df["AUC_ROC"],
            name="AUC-ROC",
            text=torneo_df["AUC_ROC"].map(lambda x: f"{x:.4f}"),
            textposition="outside",
        )
    )
    fig_metricas.add_trace(
        go.Bar(
            x=torneo_df["Modelo"],
            y=torneo_df["F1_Score"],
            name="F1-Score",
            text=torneo_df["F1_Score"].map(lambda x: f"{x:.4f}"),
            textposition="outside",
        )
    )
    fig_metricas.update_layout(
        title="Rendimiento predictivo por modelo",
        barmode="group",
        yaxis_title="Métrica",
        yaxis_range=[0, 1.05],
        xaxis_title="",
    )
    fig_metricas.update_xaxes(tickangle=-18)
    fig_metricas = estilo_figura(fig_metricas, 500)

    # 2. Tiempo de entrenamiento.
    tiempo = torneo_df.sort_values("Tiempo_Train_s", ascending=True)
    fig_tiempo = px.bar(
        tiempo,
        x="Tiempo_Train_s",
        y="Modelo",
        orientation="h",
        text="Tiempo_Train_s",
        title="Tiempo de entrenamiento (menor es mejor)",
        labels={"Tiempo_Train_s": "Segundos", "Modelo": ""},
        hover_data=["Arquitectura", "Speedup_vs_Seq"],
    )
    fig_tiempo.update_traces(texttemplate="%{text:.3f} s", textposition="outside")
    fig_tiempo = estilo_figura(fig_tiempo, 500)

    # 3. Speedup frente al Random Forest secuencial.
    speedup = torneo_df.sort_values("Speedup_vs_Seq", ascending=False)
    fig_speedup = px.bar(
        speedup,
        x="Modelo",
        y="Speedup_vs_Seq",
        text="Speedup_vs_Seq",
        title="Speedup frente a Random Forest secuencial",
        labels={"Speedup_vs_Seq": "Speedup (×)", "Modelo": ""},
        hover_data=["Arquitectura", "Tiempo_Train_s"],
    )
    fig_speedup.update_traces(texttemplate="%{text:.2f}×", textposition="outside")
    fig_speedup.update_xaxes(tickangle=-18)
    fig_speedup = estilo_figura(fig_speedup, 500)

    # 4. Frontera HPC: throughput vs AUC-ROC.
    fig_throughput = px.scatter(
        torneo_df,
        x="Throughput_reg_s",
        y="AUC_ROC",
        text="Modelo",
        size="F1_Score",
        title="Frontera HPC: velocidad de inferencia vs precisión",
        labels={
            "Throughput_reg_s": "Throughput (registros/segundo)",
            "AUC_ROC": "AUC-ROC",
            "F1_Score": "F1",
        },
        hover_data=[
            "Arquitectura",
            "Recall",
            "Precision",
            "F1_Score",
            "Tiempo_Inf_s",
            "RAM_Pico_MB",
        ],
    )
    fig_throughput.update_traces(textposition="top center", marker={"line": {"width": 1}})
    fig_throughput = estilo_figura(fig_throughput, 500)

    return fig_metricas, fig_tiempo, fig_speedup, fig_throughput


FIG_TORNEO_METRICAS, FIG_TORNEO_TIEMPO, FIG_TORNEO_SPEEDUP, FIG_TORNEO_THROUGHPUT = crear_figuras_torneo()


# ============================================================
# VISTA EJECUTIVA: IMPACTO DEL TORNEO EN DICTÁMENES COGNITIVOS
# Valores provenientes del tablero ejecutivo proporcionado para el proyecto.
# ============================================================

KPI_TORNEO_COGNITIVO = {
    "acreditados": 214,
    "criticos": 53,
    "prob_impago": 63.5,
    "conversion_uma_pesos": 211,
}

SHAP_FACTORES = pd.DataFrame({
    "Factor": [
        "Ingresos ≤ 2.6 UMAs mensuales (población vulnerable)",
        "Acreditado adulto mayor (60 años o más)",
        "Carga financiera elevada en UMAs por acción",
        "Brecha histórica Salario Mínimo / UMA",
        "Organismo Comisión Nacional Bancaria y de Valores (CNBV)",
    ],
    "Casos": [150, 103, 93, 201, 94],
    "Impacto_SHAP": [2.54, 1.93, 1.08, 0.75, 0.57],
})

DICTAMENES_ORGANISMO = pd.DataFrame({
    "Organismo": ["INVI", "CNBV", "INFONAVIT", "FOVISSSTE", "Banjercito", "CONAVI"],
    "Total": [84, 84, 27, 13, 5, 1],
    "Riesgo_Critico": [25, 20, 1, 5, 2, 0],
})
DICTAMENES_ORGANISMO["Riesgo_Alto"] = (
    DICTAMENES_ORGANISMO["Total"] - DICTAMENES_ORGANISMO["Riesgo_Critico"]
)


def crear_figura_shap_cognitivo():
    df = SHAP_FACTORES.iloc[::-1].copy()
    etiquetas = [f"{f}<br>({c} casos)" for f, c in zip(df["Factor"], df["Casos"])]

    fig = go.Figure(go.Bar(
        x=df["Impacto_SHAP"],
        y=etiquetas,
        orientation="h",
        marker={"color": VERDE},
        text=[f"+{v:.2f}" for v in df["Impacto_SHAP"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "%{y}<br>Impacto SHAP: %{x:.2f}<extra></extra>"
        ),
    ))

    fig.update_layout(
        title={"text": "1. ¿Por qué entran en riesgo? (Impacto SHAP)", "x": 0.5},
        xaxis_title="Empuje promedio hacia el impago (+log-odds)",
        yaxis_title="",
        showlegend=False,
        margin={"l": 350, "r": 80, "t": 70, "b": 60},
    )
    fig = estilo_figura(fig, 520)
    fig.update_xaxes(range=[0, 3.15])
    fig.update_yaxes(gridcolor="rgba(124,76,229,0.05)")
    return fig


def crear_figura_dictamenes_organismo():
    df = DICTAMENES_ORGANISMO.copy()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["Organismo"],
        x=df["Riesgo_Alto"],
        orientation="h",
        name="Riesgo Alto (161)",
        marker={"color": "#f59e0b"},
        hovertemplate="%{y}<br>Riesgo alto: %{x}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=df["Organismo"],
        x=df["Riesgo_Critico"],
        orientation="h",
        name="Riesgo Crítico (53)",
        marker={"color": "#dc2626"},
        hovertemplate="%{y}<br>Riesgo crítico: %{x}<extra></extra>",
    ))

    for _, row in df.iterrows():
        fig.add_annotation(
            x=row["Total"] + 1.5,
            y=row["Organismo"],
            text=f"<b>{int(row['Total'])}</b> ({int(row['Riesgo_Critico'])} crít.)",
            showarrow=False,
            xanchor="left",
            font={"size": 12, "color": TEXTO},
        )

    fig.update_layout(
        title={"text": "2. ¿Dónde actuar primero? (Dictámenes por Organismo)", "x": 0.5},
        barmode="stack",
        xaxis_title="Número de acreditados dictaminados",
        yaxis_title="",
        margin={"l": 100, "r": 100, "t": 70, "b": 70},
        legend={"orientation": "h", "y": -0.18, "x": 0.56},
    )
    fig = estilo_figura(fig, 520)
    fig.update_xaxes(range=[0, 100])
    fig.update_yaxes(categoryorder="array", categoryarray=list(df["Organismo"])[::-1])
    return fig


FIG_SHAP_COGNITIVO = crear_figura_shap_cognitivo()
FIG_DICTAMENES_ORGANISMO = crear_figura_dictamenes_organismo()


def tarjeta_kpi_torneo_cognitivo(titulo, valor, detalle, icono):
    return html.Div([
        html.Div([
            html.Span(icono, style={"fontSize": "22px"}),
            html.Span(titulo, style={"fontSize": "13px", "fontWeight": "800"}),
        ], style={"display": "flex", "gap": "9px", "alignItems": "center"}),
        html.Div(valor, style={
            "fontSize": "31px",
            "fontWeight": "900",
            "margin": "12px 0 9px",
            "color": VERDE_CLARO,
        }),
        html.Div(detalle, style={
            "display": "inline-block",
            "padding": "6px 10px",
            "borderRadius": "999px",
            "backgroundColor": "#eee8ff",
            "border": "1px solid #cdbcf1",
            "fontSize": "11px",
            "color": "#7047d0",
        }),
    ], style={
        **CARD,
        "textAlign": "left",
        "minHeight": "125px",
        "padding": "18px 20px",
    })


def crear_figura_torneo_resumen():
    if torneo_df.empty:
        return figura_vacia("Torneo de algoritmos", "Falta torneo_resultados_hpc.csv")

    preferidos = ["HistGradientBoosting HPC", "Random Forest HPC", "Logistic Regression"]
    mini = torneo_df[torneo_df["Modelo"].isin(preferidos)].copy()
    if mini.empty:
        mini = torneo_df.nlargest(3, "AUC_ROC").copy()
    mini = mini.sort_values("AUC_ROC", ascending=True)

    fig = go.Figure(go.Bar(
        x=mini["AUC_ROC"],
        y=mini["Modelo"],
        orientation="h",
        text=mini["AUC_ROC"].map(lambda x: f"{x:.4f}"),
        textposition="outside",
        marker={"color": VERDE},
        hovertemplate="%{y}<br>AUC-ROC: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(title="Rendimiento predictivo (AUC-ROC)", xaxis_title="AUC-ROC", yaxis_title="", xaxis_range=[0, 1.0], showlegend=False)
    return estilo_figura(fig, 300)


FIG_TORNEO_RESUMEN = crear_figura_torneo_resumen()


def tarjeta_torneo(titulo, valor, descripcion):
    return html.Div(
        [
            html.Div(
                titulo,
                style={
                    "fontSize": "13px",
                    "fontWeight": "bold",
                    "letterSpacing": "0.7px",
                    "color": VERDE,
                    "textTransform": "uppercase",
                },
            ),
            html.H2(valor, style={"margin": "10px 0 8px 0"}),
            html.P(
                descripcion,
                style={"color": TEXTO_SECUNDARIO, "margin": 0, "lineHeight": "1.5"},
            ),
        ],
        style={
            **CARD,
            "textAlign": "left",
            "border": f"1px solid {BORDE}",
            "minHeight": "150px",
        },
    )


def color_alerta(nivel):
    return {
        "Bajo": "#22c55e",
        "Medio": "#eab308",
        "Alto": "#ef4444",
        "Positivo": "#22c55e",
        "Estable": "#60a5fa",
    }.get(nivel, "#9ca3af")


def tarjeta_alerta(titulo, valor, descripcion, nivel):
    color = color_alerta(nivel)
    return html.Div(
        [
            html.Div(
                [
                    html.Div(titulo, style={"fontWeight": "bold", "fontSize": "16px"}),
                    html.Div(nivel, style={"color": color, "fontWeight": "bold", "fontSize": "13px"}),
                ],
                style={"display": "flex", "justifyContent": "space-between", "gap": "10px"},
            ),
            html.H2(valor, style={"marginBottom": "8px"}),
            html.P(descripcion, style={"color": TEXTO_SECUNDARIO, "marginBottom": "0", "fontSize": "14px"}),
        ],
        style={**CARD, "textAlign": "left", "borderLeft": f"5px solid {color}"},
    )


def filtrar_dataframe(municipio, organismo, tipo, modalidad):
    df = predicciones.copy()
    for valor, columna in [
        (municipio, "municipio"),
        (organismo, "organismo"),
        (tipo, "tipo"),
        (modalidad, "modalidad"),
    ]:
        if valor != "Todos" and columna in df.columns:
            df = df[df[columna] == valor]
    return df


# ============================================================
# 6. IMPORTANCIAS DEL RANDOM FOREST FINAL
# ============================================================

# Importancias reales extraídas del Random Forest final.
# Se dejan embebidas para que Railway pueda mostrar esta gráfica
# aunque el archivo .joblib no esté publicado.
IMPORTANCIAS_RF_FINAL = pd.DataFrame([
    {"variable": "monto_promedio_accion_uma", "importancia": 0.141901},
    {"variable": "monto_por_accion", "importancia": 0.140995},
    {"variable": "monto", "importancia": 0.126947},
    {"variable": "acciones", "importancia": 0.090426},
    {"variable": "mes", "importancia": 0.069299},
    {"variable": "organismo_Banco Nacional del Ejército, Fuerza Aérea y Armada", "importancia": 0.068391},
    {"variable": "organismo_Comisión Nacional Bancaria y de Valores (CNBV)", "importancia": 0.042697},
    {"variable": "organismo_Instituto del Fondo Nacional de la Vivienda para los Trabajadores", "importancia": 0.041850},
    {"variable": "tipo_Cofinanciamientos y subsidios", "importancia": 0.034891},
    {"variable": "tipo_Crédito individual", "importancia": 0.033279},
    {"variable": "modalidad_Mejoramientos", "importancia": 0.015662},
    {"variable": "destino_Vivienda usada", "importancia": 0.014954},
    {"variable": "destino_Mejoramientos", "importancia": 0.014669},
    {"variable": "organismo_Fondo de la Vivienda del Instituto de Seguridad y Servicios Sociales de los Trabajadores del Estado", "importancia": 0.014304},
    {"variable": "modalidad_Vivienda usada", "importancia": 0.014300},
])


def nombre_importancia_corto(variable):
    nombres = {
        "monto_promedio_accion_uma": "Monto promedio por acción (UMA)",
        "monto_por_accion": "Monto por acción",
        "monto": "Monto",
        "acciones": "Acciones",
        "mes": "Mes",
        "organismo_Banco Nacional del Ejército, Fuerza Aérea y Armada": "Banjercito",
        "organismo_Comisión Nacional Bancaria y de Valores (CNBV)": "CNBV",
        "organismo_Instituto del Fondo Nacional de la Vivienda para los Trabajadores": "INFONAVIT",
        "tipo_Cofinanciamientos y subsidios": "Cofinanciamientos y subsidios",
        "tipo_Crédito individual": "Crédito individual",
        "modalidad_Mejoramientos": "Modalidad: Mejoramientos",
        "destino_Vivienda usada": "Destino: Vivienda usada",
        "destino_Mejoramientos": "Destino: Mejoramientos",
        "organismo_Fondo de la Vivienda del Instituto de Seguridad y Servicios Sociales de los Trabajadores del Estado": "FOVISSSTE",
        "modalidad_Vivienda usada": "Modalidad: Vivienda usada",
    }
    return nombres.get(variable, variable.replace("_", " "))


def crear_fig_importancia_final():
    imp = IMPORTANCIAS_RF_FINAL.copy()
    imp["Variable"] = imp["variable"].apply(nombre_importancia_corto)
    imp["Importancia (%)"] = imp["importancia"] * 100
    imp = imp.sort_values("Importancia (%)", ascending=True)

    fig = px.bar(
        imp,
        x="Importancia (%)",
        y="Variable",
        orientation="h",
        text="Importancia (%)",
        title="Importancia de variables · Random Forest final",
        custom_data=["variable"],
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Importancia: %{x:.2f}%<br>"
            "%{customdata[0]}"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        height=620,
        margin=dict(l=240, r=70, t=75, b=55),
        xaxis_title="Importancia relativa (%)",
        yaxis_title="",
        showlegend=False,
    )

    fig.update_xaxes(
        range=[0, max(16, imp["Importancia (%)"].max() * 1.18)],
        ticksuffix="%",
    )

    return estilo_figura(fig, 620)


FIG_IMPORTANCIA_FINAL = crear_fig_importancia_final()

# ============================================================
# 7. CONTEXTO 2025 PARA PREDICCIÓN INDIVIDUAL
# ============================================================

contexto_2026 = {}
for variable in CONTEXTO_FEATURES:
    if variable in predicciones.columns:
        contexto_2026[variable] = pd.to_numeric(
            predicciones[variable], errors="coerce"
        ).median()


# ============================================================
# 8. GRÁFICAS ESTÁTICAS DE CONTEXTO
# ============================================================

filas_riesgo = []
for columna, nombre in [
    ("mora_pct", "Mora"),
    ("impago_pct", "Impago"),
    ("tasa_siniestros", "Siniestros"),
]:
    if columna in contexto.columns:
        for _, fila in contexto.iterrows():
            if pd.notna(fila[columna]):
                filas_riesgo.append({
                    "Año": int(fila["año"]),
                    "Indicador": nombre,
                    "Porcentaje": fila[columna] * 100,
                })

ctx_riesgo = pd.DataFrame(filas_riesgo)
if len(ctx_riesgo):
    FIG_CONTEXTO_RIESGO = px.line(
        ctx_riesgo,
        x="Año",
        y="Porcentaje",
        color="Indicador",
        markers=True,
        title="Evolución del riesgo crediticio",
    )
    FIG_CONTEXTO_RIESGO = estilo_figura(FIG_CONTEXTO_RIESGO)
else:
    FIG_CONTEXTO_RIESGO = figura_vacia("Riesgo crediticio")

filas_credito = []
for columna, nombre in [
    ("credito_promedio", "Crédito promedio"),
    ("saldo_promedio", "Saldo promedio"),
    ("enganche_promedio", "Enganche promedio"),
]:
    if columna in contexto.columns:
        for _, fila in contexto.iterrows():
            if pd.notna(fila[columna]):
                filas_credito.append({
                    "Año": int(fila["año"]),
                    "Indicador": nombre,
                    "Monto": fila[columna],
                })

ctx_credito = pd.DataFrame(filas_credito)
if len(ctx_credito):
    FIG_CONTEXTO_CREDITO = px.line(
        ctx_credito,
        x="Año",
        y="Monto",
        color="Indicador",
        markers=True,
        title="Crédito, saldo y enganche promedio",
    )
    FIG_CONTEXTO_CREDITO = estilo_figura(FIG_CONTEXTO_CREDITO)
else:
    FIG_CONTEXTO_CREDITO = figura_vacia("Crédito promedio")


# ============================================================
# 9. APP / COMPONENTES
# ============================================================

server = Flask(__name__)

@server.route("/")
def portal_inicio():
    return send_from_directory(BASE_DIR, "index.html")

@server.route("/health")
def health():
    return {"status": "ok"}, 200

app = Dash(
    __name__,
    server=server,
    url_base_pathname="/dash/",
    suppress_callback_exceptions=True,
)
app.title = "Vulnerabilidad Socioeconómica"


def tarjeta_kpi(titulo, component_id):
    return html.Div(
        [
            html.Div(titulo, style={"fontSize": "14px", "color": TEXTO_SECUNDARIO, "marginBottom": "8px"}),
            html.Div(id=component_id, style={"fontSize": "27px", "fontWeight": "bold"}),
        ],
        style=CARD,
    )


filtros = html.Div(
    [
        html.Div([
            html.Label("Municipio", style={"fontSize": "12px", "marginBottom": "6px", "display": "block"}),
            dcc.Dropdown(id="filtro-municipio", options=opciones_dropdown(predicciones, "municipio"), value="Todos", clearable=False, style=DROPDOWN_STYLE),
        ]),
        html.Div([
            html.Label("Organismo", style={"fontSize": "12px", "marginBottom": "6px", "display": "block"}),
            dcc.Dropdown(id="filtro-organismo", options=opciones_dropdown(predicciones, "organismo"), value="Todos", clearable=False, style=DROPDOWN_STYLE),
        ]),
        html.Div([
            html.Label("Tipo", style={"fontSize": "12px", "marginBottom": "6px", "display": "block"}),
            dcc.Dropdown(id="filtro-tipo", options=opciones_dropdown(predicciones, "tipo"), value="Todos", clearable=False, style=DROPDOWN_STYLE),
        ]),
        html.Div([
            html.Label("Modalidad", style={"fontSize": "12px", "marginBottom": "6px", "display": "block"}),
            dcc.Dropdown(id="filtro-modalidad", options=opciones_dropdown(predicciones, "modalidad"), value="Todos", clearable=False, style=DROPDOWN_STYLE),
        ]),
    ],
    id="proto-filters",
    style={
        "display": "grid",
        "gridTemplateColumns": "repeat(4, minmax(150px, 1fr))",
        "gap": "12px",
        "minWidth": "620px",
    },
)


# ============================================================
# 10. RED NEURONAL — GRÁFICAS TÉCNICAS
# ============================================================

NN_CLASES = [
    "Seguimiento",
    "Apoyo parcial",
    "Reestructuración",
]

NN_CM = np.array([
    [13016, 2155, 0],
    [818, 4273, 275],
    [0, 212, 1099],
])

NN_METRICAS_CLASE = pd.DataFrame({
    "Clase": NN_CLASES,
    "Precision": [0.941, 0.644, 0.800],
    "Recall": [0.858, 0.796, 0.838],
    "F1": [0.898, 0.712, 0.819],
})

FIG_NN_CONFUSION = go.Figure(
    data=go.Heatmap(
        z=NN_CM,
        x=NN_CLASES,
        y=NN_CLASES,
        text=NN_CM,
        texttemplate="%{text:,}",
        hovertemplate=(
            "Clase real: %{y}<br>"
            "Predicción: %{x}<br>"
            "Casos: %{z:,}"
            "<extra></extra>"
        ),
        colorscale=[
            [0.0, "#f3efff"],
            [0.25, "#d7c8fb"],
            [0.55, "#a98bed"],
            [0.80, "#7c4ce5"],
            [1.0, "#4f2aa5"],
        ],
        colorbar=dict(
            title=dict(
                text="Casos",
                font=dict(color=TEXTO),
            ),
            tickfont=dict(color=TEXTO),
        ),
    )
)

FIG_NN_CONFUSION.update_layout(
    title="Matriz de confusión — TEST",
    xaxis_title="Predicción",
    yaxis_title="Clase real",
)
FIG_NN_CONFUSION = estilo_figura(FIG_NN_CONFUSION, 470)

_nn_metricas_long = NN_METRICAS_CLASE.melt(
    id_vars="Clase",
    var_name="Métrica",
    value_name="Valor",
)

FIG_NN_METRICAS = px.bar(
    _nn_metricas_long,
    x="Clase",
    y="Valor",
    color="Métrica",
    barmode="group",
    text="Valor",
    title="Precision, Recall y F1 por nivel de apoyo",
    color_discrete_sequence=[
        "#7c4ce5",
        "#a98bed",
        "#c8b6f2",
    ],
)

FIG_NN_METRICAS.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside",
)

FIG_NN_METRICAS.update_yaxes(
    range=[0, 1.05],
    title="Métrica",
)

FIG_NN_METRICAS = estilo_figura(FIG_NN_METRICAS, 470)


# ============================================================
# 10. RED NEURONAL — DÓNDE ESTÁ LA DEUDA
# ============================================================
# Esta visualización reproduce los resultados ejecutivos del análisis
# de la red neuronal mostrados en la entrega del proyecto.
# Se mantiene independiente de los filtros del Random Forest porque
# corresponde a un experimento/modelo complementario.

RN_DEUDA = pd.DataFrame({
    "Alcaldía": [
        "Iztapalapa",
        "Cuauhtémoc",
        "Gustavo A. Madero",
        "Benito Juárez",
        "Iztacalco",
        "Azcapotzalco",
        "Coyoacán",
        "Álvaro Obregón",
        "Venustiano Carranza",
        "Miguel Hidalgo",
    ],
    "Monto_riesgo_millones": [8937, 8613, 7827, 6975, 6946, 6920, 6278, 6135, 6104, 5730],
    "Casos_graves_pct": [4.7, 4.0, 6.5, 6.1, 4.3, 5.7, 3.8, 5.1, 3.9, 4.3],
})

# Para barras horizontales, Plotly coloca el primer elemento abajo.
# Invertimos el orden para conservar el ranking visual de mayor a menor.
_rn_plot = RN_DEUDA.iloc[::-1].copy()

# Top 3 en azul más intenso; resto en azul suave, igual que la referencia.
_top3 = set(RN_DEUDA.head(3)["Alcaldía"])
_colores_deuda = [
    "#397bb7" if alcaldia in _top3 else "#9fb2cc"
    for alcaldia in _rn_plot["Alcaldía"]
]

FIG_RN_DEUDA = go.Figure()

FIG_RN_DEUDA.add_trace(go.Bar(
    x=_rn_plot["Monto_riesgo_millones"],
    y=_rn_plot["Alcaldía"],
    orientation="h",
    marker={"color": _colores_deuda, "line": {"width": 0}},
    text=[f"${v:,.0f} M" for v in _rn_plot["Monto_riesgo_millones"]],
    textposition="outside",
    cliponaxis=False,
    hovertemplate=(
        "<b>%{y}</b><br>"
        "Monto en riesgo: $%{x:,.0f} M"
        "<extra></extra>"
    ),
    name="Monto en riesgo",
))

# Columna visual de casos graves a la derecha.
max_monto_rn = float(RN_DEUDA["Monto_riesgo_millones"].max())
for _, fila in _rn_plot.iterrows():
    grave = float(fila["Casos_graves_pct"])
    FIG_RN_DEUDA.add_annotation(
        x=max_monto_rn * 1.37,
        y=fila["Alcaldía"],
        text=f"{grave:.1f}%",
        showarrow=False,
        xanchor="center",
        yanchor="middle",
        font={
            "size": 15,
            "color": "#c36b1f" if grave >= 6.0 else TEXTO_SECUNDARIO,
            "family": "Arial Black" if grave >= 6.0 else "Arial",
        },
    )

# Encabezados de las tres columnas.
FIG_RN_DEUDA.add_annotation(
    x=-0.15,
    y=1.08,
    xref="paper",
    yref="paper",
    text="<b>Alcaldía</b>",
    showarrow=False,
    xanchor="left",
    font={"size": 14, "color": TEXTO_SECUNDARIO},
)
FIG_RN_DEUDA.add_annotation(
    x=0.20,
    y=1.08,
    xref="paper",
    yref="paper",
    text="<b>Monto en riesgo (millones de pesos)</b>",
    showarrow=False,
    xanchor="left",
    font={"size": 14, "color": TEXTO_SECUNDARIO},
)
FIG_RN_DEUDA.add_annotation(
    x=1.08,
    y=1.08,
    xref="paper",
    yref="paper",
    text="<b>Casos graves</b>",
    showarrow=False,
    xanchor="center",
    font={"size": 14, "color": TEXTO_SECUNDARIO},
)

FIG_RN_DEUDA.update_layout(
    template="plotly_white",
    height=690,
    title={
        "text": (
            "<span style='font-size:13px;color:#5d7da7;'>"
            "DÓNDE ESTÁ LA DEUDA"
            "</span><br>"
            "<b>Iztapalapa, Cuauhtémoc y Gustavo A. Madero<br>"
            "concentran 29% del monto en riesgo</b>"
        ),
        "x": 0.01,
        "xanchor": "left",
        "y": 0.98,
        "yanchor": "top",
        "font": {"size": 27, "color": TEXTO},
    },
    paper_bgcolor=CARD_COLOR,
    plot_bgcolor=CARD_COLOR,
    font={"color": TEXTO},
    showlegend=False,
    margin={"l": 230, "r": 180, "t": 155, "b": 80},
    xaxis={
        "range": [0, max_monto_rn * 1.48],
        "showgrid": False,
        "showticklabels": False,
        "zeroline": False,
        "title": "",
        "fixedrange": True,
    },
    yaxis={
        "title": "",
        "showgrid": False,
        "tickfont": {"size": 14, "color": TEXTO},
        "fixedrange": True,
    },
)

FIG_RN_DEUDA.add_annotation(
    x=0,
    y=-0.16,
    xref="paper",
    yref="paper",
    text=(
        "Las 10 alcaldías con mayor monto. Casos graves = créditos que requieren "
        "reestructuración; en naranja, las más altas."
    ),
    showarrow=False,
    xanchor="left",
    font={"size": 13, "color": TEXTO_SECUNDARIO},
)


# ============================================================
# MAPA REUTILIZABLE PARA EL RESUMEN EJECUTIVO
# ============================================================


def crear_mapa_resumen(df, altura=500):
    if df.empty:
        return figura_vacia("Mapa CDMX", "No hay datos con estos filtros.")

    mapa_df = (
        df.groupby(["municipio", "municipio_normalizado"], as_index=False)
        .agg(Registros=(COL_PRED, "size"), Vulnerables=(COL_PRED, "sum"), Probabilidad=(COL_PROB, "mean"))
    )
    mapa_df["Porcentaje"] = mapa_df["Vulnerables"] / mapa_df["Registros"] * 100
    mapa_df["Probabilidad_pct"] = mapa_df["Probabilidad"] * 100

    fig = px.choropleth(
        mapa_df,
        geojson=geojson_cdmx,
        locations="municipio_normalizado",
        featureidkey="properties.nombre_normalizado",
        color="Porcentaje",
        hover_name="municipio",
        hover_data={"municipio_normalizado": False, "Registros": True, "Vulnerables": True, "Porcentaje": ":.2f", "Probabilidad_pct": ":.2f"},
        labels={"Porcentaje": "% Vulnerabilidad", "Probabilidad_pct": "Probabilidad media %"},
        color_continuous_scale=[[0.00,"#0b8d4b"],[0.25,"#71cf69"],[0.50,"#e8df79"],[0.75,"#f2a34e"],[1.00,"#d92f2f"]],
        range_color=(0, LIMITE_COLOR_MAPA),
    )
    fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator", bgcolor=CARD_COLOR)
    fig.update_traces(marker_line_color="#55416f", marker_line_width=1.5)
    fig.update_layout(
        height=altura, paper_bgcolor=CARD_COLOR, plot_bgcolor=CARD_COLOR, geo_bgcolor=CARD_COLOR, font={"color":TEXTO},
        coloraxis_colorbar={"title":"% Vulnerabilidad","thickness":14,"len":0.62},
        margin={"l":0,"r":10,"t":10,"b":0},
    )
    return fig


# ============================================================
# 10. TABS
# ============================================================


# ============================================================
# RESUMEN EJECUTIVO
# ============================================================


def tarjeta_kpi_ejecutivo(icono, titulo, component_id, subtitulo):
    return html.Div([
        html.Div(icono, style={"fontSize":"29px","paddingRight":"14px","borderRight":f"1px solid {BORDE}","minWidth":"48px","textAlign":"center"}),
        html.Div([
            html.Div(titulo, style={"fontSize":"14px","fontWeight":"700"}),
            html.Div(id=component_id, style={"fontSize":"31px","fontWeight":"900","color":VERDE,"lineHeight":"1.1","marginTop":"4px"}),
            html.Div(subtitulo, style={"fontSize":"11px","color":TEXTO_SECUNDARIO,"marginTop":"6px"}),
        ]),
    ], style={**CARD,"display":"flex","alignItems":"center","gap":"14px","textAlign":"left","padding":"18px 20px"})


tab_ejecutivo = html.Div([
    html.Div([
        tarjeta_kpi_ejecutivo("👥", "Vulnerables", "ejec-pct-vulnerable", "clasificados como vulnerables"),
        tarjeta_kpi_ejecutivo("🎯", "Recall", "ejec-recall", "sensibilidad del modelo"),
        tarjeta_kpi_ejecutivo("⚠", "FPR", "ejec-fpr", "tasa de falsos positivos"),
        tarjeta_kpi_ejecutivo("▥", "ROC-AUC", "ejec-roc", "capacidad de discriminación"),
        html.Div([
            html.Div("☷", style={"fontSize":"29px","paddingRight":"14px","borderRight":f"1px solid {BORDE}","minWidth":"48px","textAlign":"center"}),
            html.Div([
                html.Div("Umbral", style={"fontSize":"14px","fontWeight":"700"}),
                html.Div(f"{UMBRAL:.2f}", style={"fontSize":"31px","fontWeight":"900","color":VERDE,"lineHeight":"1.1","marginTop":"4px"}),
                html.Div("modelo definitivo", style={"fontSize":"11px","color":TEXTO_SECUNDARIO,"marginTop":"6px"}),
            ]),
        ], style={**CARD,"display":"flex","alignItems":"center","gap":"14px","textAlign":"left","padding":"18px 20px"}),
    ], style={"display":"grid","gridTemplateColumns":"repeat(5, minmax(170px, 1fr))","gap":"14px","marginBottom":"16px"}),

    html.Div([
        html.Div([
            html.H2("📍 Vulnerabilidad por alcaldía (CDMX)", style={"margin":"0 0 4px","fontSize":"21px"}),
            html.P("Porcentaje de registros clasificados como vulnerables · 2026", style={"margin":"0 0 8px","color":TEXTO_SECUNDARIO}),
            dcc.Graph(id="ejec-mapa", config={"displayModeBar":False,"responsive":True}, style={"height":"500px"}),
        ], style={**GRAPH_CARD,"padding":"18px"}),
        html.Div([
            html.H2("▥ Top 5 alcaldías", style={"margin":"0 0 4px","fontSize":"21px"}),
            html.P("Mayor porcentaje de vulnerabilidad · 2026", style={"margin":"0 0 8px","color":TEXTO_SECUNDARIO}),
            dcc.Graph(id="grafica-ejecutiva-top5", config={"displayModeBar":False,"responsive":True}, style={"height":"500px"}),
        ], style={**GRAPH_CARD,"padding":"18px"}),
    ], style={"display":"grid","gridTemplateColumns":"1.9fr 1fr","gap":"16px","marginBottom":"16px"}),

    # Vista territorial de deuda en riesgo. Sustituye el resumen del torneo
    # y el bloque ejecutivo de Red neuronal.
    html.Div([
        html.H2("📊 Dónde está la deuda", style={"margin":"0 0 4px","fontSize":"21px"}),
        html.P(
            "Monto en riesgo y proporción de casos graves por alcaldía.",
            style={"margin":"0 0 8px","color":TEXTO_SECUNDARIO},
        ),
        dcc.Graph(
            figure=FIG_RN_DEUDA,
            config={"displayModeBar":False,"responsive":True},
            style={"height":"690px","width":"100%"},
        ),
    ], style={**GRAPH_CARD,"padding":"18px","width":"100%"}),
], style={"padding":"16px 0 0"})

tab_resumen = html.Div([
    html.H2("Resumen del modelo definitivo"),
    html.Div([
        tarjeta_kpi("Registros analizados", "kpi-registros"),
        tarjeta_kpi("Vulnerables predichos", "kpi-vulnerables"),
        tarjeta_kpi("% vulnerable", "kpi-pct"),
        tarjeta_kpi("Probabilidad promedio", "kpi-prob"),
        tarjeta_kpi("Nivel de riesgo", "kpi-riesgo"),
        tarjeta_kpi("Monto total", "kpi-monto"),
        tarjeta_kpi("Acciones", "kpi-acciones"),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(170px, 1fr))",
        "gap": "15px",
        "marginBottom": "25px",
    }),
    html.Div([
        html.Div(dcc.Graph(id="grafica-probabilidad"), style=GRAPH_CARD),
        html.Div(dcc.Graph(id="grafica-niveles-riesgo"), style=GRAPH_CARD),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))",
        "gap": "20px",
    }),
], style={"padding": "20px"})


tab_modelo = html.Div([

    # ========================================================
    # RED NEURONAL DENTRO DEL APARTADO "MODELO"
    # ========================================================
    html.Div([
        html.Div([
            html.Div(
                "RED NEURONAL · APOYO CREDITICIO",
                style={
                    "fontSize": "13px",
                    "fontWeight": "900",
                    "letterSpacing": "1.6px",
                    "color": VERDE,
                    "marginBottom": "8px",
                },
            ),
            html.H2(
                "Clasificación del nivel de intervención recomendado",
                style={"margin": "0 0 8px 0"},
            ),
            html.P(
                "La red neuronal complementa el análisis principal clasificando "
                "cada caso en seguimiento, apoyo parcial o reestructuración.",
                style={
                    "color": TEXTO_SECUNDARIO,
                    "margin": 0,
                    "maxWidth": "900px",
                },
            ),
        ]),
    ], style={"marginBottom": "22px"}),

    # KPI principales de la red neuronal
    html.Div([
        html.Div([
            html.Div(
                "Accuracy TEST",
                style={
                    "fontSize": "14px",
                    "color": TEXTO_SECUNDARIO,
                    "marginBottom": "8px",
                },
            ),
            html.Div(
                "84.2%",
                style={
                    "fontSize": "34px",
                    "fontWeight": "900",
                    "color": TEXTO,
                },
            ),
            html.Div(
                "Exactitud sobre 21,848 registros de prueba.",
                style={
                    "fontSize": "13px",
                    "color": TEXTO_SECUNDARIO,
                    "marginTop": "8px",
                    "lineHeight": "1.4",
                },
            ),
        ], style={**CARD, "textAlign": "left"}),

        html.Div([
            html.Div(
                "F1 macro",
                style={
                    "fontSize": "14px",
                    "color": TEXTO_SECUNDARIO,
                    "marginBottom": "8px",
                },
            ),
            html.Div(
                "0.809",
                style={
                    "fontSize": "34px",
                    "fontWeight": "900",
                    "color": TEXTO,
                },
            ),
            html.Div(
                "Balance de desempeño entre los tres niveles de apoyo.",
                style={
                    "fontSize": "13px",
                    "color": TEXTO_SECUNDARIO,
                    "marginTop": "8px",
                    "lineHeight": "1.4",
                },
            ),
        ], style={**CARD, "textAlign": "left"}),

        html.Div([
            html.Div(
                "Recall macro",
                style={
                    "fontSize": "14px",
                    "color": TEXTO_SECUNDARIO,
                    "marginBottom": "8px",
                },
            ),
            html.Div(
                "0.831",
                style={
                    "fontSize": "34px",
                    "fontWeight": "900",
                    "color": TEXTO,
                },
            ),
            html.Div(
                "Capacidad promedio para recuperar correctamente cada clase.",
                style={
                    "fontSize": "13px",
                    "color": TEXTO_SECUNDARIO,
                    "marginTop": "8px",
                    "lineHeight": "1.4",
                },
            ),
        ], style={**CARD, "textAlign": "left"}),

    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(210px, 1fr))",
        "gap": "15px",
        "marginBottom": "22px",
    }),

    # Gráficas técnicas
    html.Div([
        html.Div([
            html.H3(
                "Matriz de confusión",
                style={"margin": "0 0 4px", "fontSize": "19px"},
            ),
            html.P(
                "Comparación entre la clase real y la intervención recomendada por la red.",
                style={
                    "margin": "0 0 8px",
                    "color": TEXTO_SECUNDARIO,
                    "fontSize": "13px",
                },
            ),
            dcc.Graph(
                figure=FIG_NN_CONFUSION,
                config={
                    "displayModeBar": False,
                    "responsive": True,
                },
                style={"height": "500px"},
            ),
        ], style={**GRAPH_CARD, "padding": "18px"}),

        html.Div([
            html.H3(
                "Desempeño por nivel de apoyo",
                style={"margin": "0 0 4px", "fontSize": "19px"},
            ),
            html.P(
                "Precision, Recall y F1 para seguimiento, apoyo parcial y reestructuración.",
                style={
                    "margin": "0 0 8px",
                    "color": TEXTO_SECUNDARIO,
                    "fontSize": "13px",
                },
            ),
            dcc.Graph(
                figure=FIG_NN_METRICAS,
                config={
                    "displayModeBar": False,
                    "responsive": True,
                },
                style={"height": "500px"},
            ),
        ], style={**GRAPH_CARD, "padding": "18px"}),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(430px, 1fr))",
        "gap": "20px",
    }),

    # ========================================================
    # COMPONENTES OCULTOS DEL MODELO ANTERIOR
    # Se mantienen para que el callback existente no falle.
    # ========================================================
    html.Div([
        html.Div(id="modelo-accuracy"),
        html.Div(id="modelo-balanced"),
        html.Div(id="modelo-precision"),
        html.Div(id="modelo-recall"),
        html.Div(id="modelo-f1"),
        html.Div(id="modelo-roc"),
        html.Div(id="modelo-pr"),
        html.Div(id="modelo-fpr"),
        dcc.Graph(id="grafica-importancia"),
        dcc.Graph(id="grafica-confusion"),
        dcc.Graph(id="grafica-roc"),
        dcc.Graph(id="grafica-pr"),
    ], style={"display": "none"}),

], style={"padding": "20px"})


tab_vulnerabilidad = html.Div([
    html.H2("Análisis de vulnerabilidad"),
    html.Div([
        html.Div(dcc.Graph(id="grafica-municipio"), style=GRAPH_CARD),
        html.Div(dcc.Graph(id="grafica-organismo"), style=GRAPH_CARD),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(450px, 1fr))",
        "gap": "20px",
    }),
], style={"padding": "20px"})


tab_mapa = html.Div([
    html.H2("Mapa territorial de vulnerabilidad"),
    html.P(
        "Porcentaje de casos clasificados como vulnerables por alcaldía durante 2026.",
        style={"color": TEXTO_SECUNDARIO},
    ),

    # Mapa principal a todo el ancho para mejorar la lectura territorial.
    html.Div(
        dcc.Graph(
            id="mapa-vulnerabilidad-cdmx",
            style={"height": "860px", "width": "100%"},
            config={"responsive": True},
        ),
        style={
            **GRAPH_CARD,
            "width": "100%",
            "marginBottom": "20px",
        },
    ),

    # Ranking debajo del mapa para no restarle espacio horizontal.
    html.Div([
        html.H3("Top 5 alcaldías"),
        html.P(
            "Ranking actualizado con los filtros.",
            style={"color": TEXTO_SECUNDARIO},
        ),
        html.Div(id="ranking-alcaldias"),
    ], style={
        **CARD,
        "textAlign": "left",
        "width": "100%",
    }),

], style={"padding": "20px"})


tab_contexto = html.Div([
    html.H2("Contexto crediticio 2022-2025"),
    html.P("Para predecir 2026 se utiliza el contexto crediticio de 2025.", style={"color": TEXTO_SECUNDARIO}),
    html.Div([
        html.Div([html.Div("Mora"), html.H2(f"{valor_contexto('mora_pct') * 100:.2f}%" if pd.notna(valor_contexto('mora_pct')) else "--")], style=CARD),
        html.Div([html.Div("Impago"), html.H2(f"{valor_contexto('impago_pct') * 100:.2f}%" if pd.notna(valor_contexto('impago_pct')) else "--")], style=CARD),
        html.Div([html.Div("Crédito promedio"), html.H2("$" + formato_numero(valor_contexto("credito_promedio")))], style=CARD),
        html.Div([html.Div("Saldo promedio"), html.H2("$" + formato_numero(valor_contexto("saldo_promedio")))], style=CARD),
        html.Div([html.Div("Plazo promedio"), html.H2(f"{valor_contexto('plazo_promedio_meses'):.1f} meses" if pd.notna(valor_contexto('plazo_promedio_meses')) else "--")], style=CARD),
        html.Div([html.Div("Siniestros"), html.H2(f"{valor_contexto('tasa_siniestros') * 100:.2f}%" if pd.notna(valor_contexto('tasa_siniestros')) else "--")], style=CARD),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(180px, 1fr))",
        "gap": "15px",
        "marginBottom": "25px",
    }),
    html.Div([
        html.Div(dcc.Graph(figure=FIG_CONTEXTO_RIESGO), style=GRAPH_CARD),
        html.Div(dcc.Graph(figure=FIG_CONTEXTO_CREDITO), style=GRAPH_CARD),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(450px, 1fr))",
        "gap": "20px",
    }),
], style={"padding": "20px"})


tab_red_neuronal = html.Div([

    html.Div([
        html.Div(
            dcc.Graph(
                figure=FIG_NN_CONFUSION,
                config={
                    "displayModeBar": False,
                    "responsive": True,
                },
            ),
            style=GRAPH_CARD,
        ),

        html.Div(
            dcc.Graph(
                figure=FIG_NN_METRICAS,
                config={
                    "displayModeBar": False,
                    "responsive": True,
                },
            ),
            style=GRAPH_CARD,
        ),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(430px, 1fr))",
        "gap": "20px",
        "marginBottom": "20px",
    }),

    html.Div(
        dcc.Graph(
            figure=FIG_RN_DEUDA,
            config={
                "displayModeBar": False,
                "responsive": True,
            },
            style={
                "width": "100%",
                "height": "690px",
            },
        ),
        style={
            **GRAPH_CARD,
            "width": "100%",
            "padding": "8px 8px 0 8px",
        },
    ),

], style={"padding": "20px"})


tab_torneo = html.Div([
    # --------------------------------------------------------
    # VISTA EJECUTIVA DE DICTÁMENES COGNITIVOS
    # --------------------------------------------------------
    html.Div([
        html.Div([
            html.Div(
                "IMPACTO DEL TORNEO HPC",
                style={
                    "fontSize": "13px",
                    "fontWeight": "900",
                    "letterSpacing": "1.5px",
                    "color": VERDE,
                    "marginBottom": "8px",
                },
            ),
            html.H2(
                "Impacto del Torneo HPC en Dictámenes Cognitivos de Riesgo",
                style={"margin": "0 0 8px"},
            ),
            html.P(
                "Modelo ganador entrenado en paralelo (Speedup 2.74×) + Explicabilidad SHAP & NLP",
                style={"color": TEXTO_SECUNDARIO, "margin": 0},
            ),
        ]),
    ], style={"marginBottom": "20px"}),

    html.Div([
        tarjeta_kpi_torneo_cognitivo(
            "Acreditados filtrados",
            f"{KPI_TORNEO_COGNITIVO['acreditados']:,}",
            "↑ Cartera en peligro",
            "👥",
        ),
        tarjeta_kpi_torneo_cognitivo(
            "Riesgo crítico",
            f"{KPI_TORNEO_COGNITIVO['criticos']:,}",
            "↑ 24.8% del subconjunto",
            "⚠️",
        ),
        tarjeta_kpi_torneo_cognitivo(
            "Probabilidad media impago",
            f"{KPI_TORNEO_COGNITIVO['prob_impago']:.1f}%",
            "↑ Pico máx: 95.5%",
            "📈",
        ),
        tarjeta_kpi_torneo_cognitivo(
            "Conversión UMA → Pesos",
            f"{KPI_TORNEO_COGNITIVO['conversion_uma_pesos']:,}",
            "↑ 98.6% elegibles",
            "💱",
        ),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))",
        "gap": "15px",
        "marginBottom": "22px",
    }),

    html.Div([
        html.Div(
            dcc.Graph(
                figure=FIG_SHAP_COGNITIVO,
                config={"displayModeBar": False, "responsive": True},
            ),
            style=GRAPH_CARD,
        ),
        html.Div(
            dcc.Graph(
                figure=FIG_DICTAMENES_ORGANISMO,
                config={"displayModeBar": False, "responsive": True},
            ),
            style=GRAPH_CARD,
        ),
    ], style={
        "display": "grid",
        "gridTemplateColumns": "repeat(auto-fit, minmax(520px, 1fr))",
        "gap": "20px",
        "marginBottom": "26px",
    }),

], style={"padding": "20px"})


# ============================================================
# 11. LAYOUT PRINCIPAL
# ============================================================

TAB_STYLE = {
    "backgroundColor": FONDO_SECUNDARIO,
    "color": TEXTO,
    "padding": "15px 8px",
    "border": "none",
    "borderBottom": f"1px solid {BORDE}",
    "fontWeight": "600",
}
TAB_SELECTED_STYLE = {
    **TAB_STYLE,
    "backgroundColor": VERDE,
    "color": "#ffffff",
    "borderRadius": "10px 10px 0 0",
    "fontWeight": "900",
    "borderBottom": f"1px solid {VERDE}",
}

app.index_string = f"""
<!DOCTYPE html>
<html>
<head>
    {{%metas%}}<title>{{%title%}}</title>{{%favicon%}}{{%css%}}
    <style>
      body {{ margin:0; background:{FONDO}; color:{TEXTO}; }}
      .Select-control, .Select-menu-outer {{ background:{CARD_COLOR} !important; border-color:{BORDE} !important; color:{TEXTO} !important; }}
      .Select-value-label, .Select-placeholder, .Select-input > input {{ color:{TEXTO} !important; }}
      .Select-menu-outer {{ z-index:9999 !important; box-shadow:0 12px 28px rgba(79,55,130,.10) !important; }}
      .VirtualizedSelectOption {{ background:{CARD_COLOR} !important; color:{TEXTO} !important; }}
      .VirtualizedSelectFocusedOption {{ background:{CARD_COLOR_2} !important; }}
      @media (max-width: 1150px) {{ #proto-header {{ grid-template-columns:1fr !important; }} #proto-filters {{ min-width:0 !important; grid-template-columns:repeat(2,1fr) !important; }} }}
      @media (max-width: 720px) {{ #proto-filters {{ grid-template-columns:1fr !important; }} }}
    </style>
</head>
<body>{{%app_entry%}}<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer></body>
</html>
"""

app.layout = html.Div([
    html.Div([
        html.Div([
            html.Div("P",style={"width":"42px","height":"42px","borderRadius":"12px","display":"grid","placeItems":"center","background":f"linear-gradient(135deg,{VERDE},#a98bf2)","color":"#ffffff","fontWeight":"900","fontSize":"19px"}),
            html.Div("PROTO",style={"fontSize":"21px","fontWeight":"900","letterSpacing":"0.06em"}),
        ],style={"display":"flex","alignItems":"center","gap":"12px"}),
        html.Div([
            html.H1("Dashboard de Vulnerabilidad Socioeconómica",style={"fontSize":"27px","margin":0,"lineHeight":"1.15","textAlign":"left"}),
            html.Div("CDMX · Modelo final 2026",style={"color":VERDE,"fontSize":"15px","fontWeight":"700","marginTop":"4px"}),
        ]),
        filtros,
    ],id="proto-header",style={"display":"grid","gridTemplateColumns":"auto 1fr auto","gap":"28px","alignItems":"center","padding":"18px 10px","borderBottom":f"1px solid {BORDE}"}),

    dcc.Tabs(value="ejecutivo",children=[
        dcc.Tab(label="Resumen ejecutivo",value="ejecutivo",children=tab_ejecutivo,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
        dcc.Tab(label="Red neuronal",value="modelo",children=tab_modelo,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
        dcc.Tab(label="Vulnerabilidad",value="vulnerabilidad",children=tab_vulnerabilidad,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
        dcc.Tab(label="Mapa CDMX",value="mapa",children=tab_mapa,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
        dcc.Tab(label="Contexto crediticio",value="contexto",children=tab_contexto,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
        dcc.Tab(label="Torneo de algoritmos",value="torneo",children=tab_torneo,style=TAB_STYLE,selected_style=TAB_SELECTED_STYLE),
    ]),

    html.Div(tab_resumen,style={"display":"none"}),
],style={"backgroundColor":FONDO,"minHeight":"100vh","padding":"0 14px 28px","fontFamily":"Inter, Arial, sans-serif","color":TEXTO})

# ============================================================
# 12. CALLBACK RESUMEN EJECUTIVO
# ============================================================

@app.callback(
    Output("ejec-pct-vulnerable", "children"),
    Output("ejec-recall", "children"),
    Output("ejec-fpr", "children"),
    Output("ejec-roc", "children"),
    Output("ejec-mapa", "figure"),
    Output("grafica-ejecutiva-top5", "figure"),
    Input("filtro-municipio", "value"),
    Input("filtro-organismo", "value"),
    Input("filtro-tipo", "value"),
    Input("filtro-modalidad", "value"),
)
def actualizar_resumen_ejecutivo(municipio, organismo, tipo, modalidad):
    df = filtrar_dataframe(municipio, organismo, tipo, modalidad)
    if df.empty:
        vacia = figura_vacia("Sin datos", "No hay registros para los filtros seleccionados.")
        return "--", "--", "--", "--", vacia, vacia

    real = df[COL_REAL].astype(int)
    pred = df[COL_PRED].astype(int)
    prob = df[COL_PROB]
    recall = recall_score(real, pred, zero_division=0)
    auc = roc_auc_score(real, prob) if real.nunique() > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(real, pred, labels=[0,1]).ravel()
    fpr = fp/(fp+tn) if (fp+tn)>0 else np.nan
    pct_vulnerable = df[COL_PRED].mean()*100

    municipios = df.groupby("municipio",as_index=False).agg(Registros=(COL_PRED,"size"),Vulnerables=(COL_PRED,"sum"))
    municipios["Pct"] = municipios["Vulnerables"]/municipios["Registros"]*100
    top5 = municipios.sort_values(["Pct","Registros"],ascending=[False,False]).head(5).sort_values("Pct",ascending=True)

    fig_top5 = go.Figure(go.Bar(
        x=top5["Pct"],y=top5["municipio"],orientation="h",
        text=top5["Pct"].map(lambda x:f"{x:.1f}%"),textposition="outside",marker={"color":VERDE},
        customdata=np.column_stack([top5["Registros"],top5["Vulnerables"]]),
        hovertemplate="%{y}<br>Vulnerabilidad: %{x:.1f}%<br>Registros: %{customdata[0]:,}<br>Vulnerables: %{customdata[1]:,}<extra></extra>",
    ))
    fig_top5.update_layout(xaxis_title="% Vulnerabilidad",yaxis_title="",showlegend=False,xaxis_range=[0,max(50,float(top5["Pct"].max())*1.18)])
    fig_top5=estilo_figura(fig_top5,500)
    fig_mapa=crear_mapa_resumen(df,500)

    return f"{pct_vulnerable:.1f}%",f"{recall*100:.1f}%",(f"{fpr*100:.1f}%" if pd.notna(fpr) else "--"),(f"{auc:.4f}" if pd.notna(auc) else "--"),fig_mapa,fig_top5

# ============================================================
# 12. CALLBACK PRINCIPAL
# ============================================================

@app.callback(
    Output("kpi-registros", "children"),
    Output("kpi-vulnerables", "children"),
    Output("kpi-pct", "children"),
    Output("kpi-prob", "children"),
    Output("kpi-riesgo", "children"),
    Output("kpi-monto", "children"),
    Output("kpi-acciones", "children"),
    Output("modelo-accuracy", "children"),
    Output("modelo-balanced", "children"),
    Output("modelo-precision", "children"),
    Output("modelo-recall", "children"),
    Output("modelo-f1", "children"),
    Output("modelo-roc", "children"),
    Output("modelo-pr", "children"),
    Output("modelo-fpr", "children"),
    Output("grafica-probabilidad", "figure"),
    Output("grafica-niveles-riesgo", "figure"),
    Output("grafica-importancia", "figure"),
    Output("grafica-confusion", "figure"),
    Output("grafica-roc", "figure"),
    Output("grafica-pr", "figure"),
    Output("grafica-municipio", "figure"),
    Output("grafica-organismo", "figure"),
    Input("filtro-municipio", "value"),
    Input("filtro-organismo", "value"),
    Input("filtro-tipo", "value"),
    Input("filtro-modalidad", "value"),
)
def actualizar_dashboard(municipio, organismo, tipo, modalidad):
    df = filtrar_dataframe(municipio, organismo, tipo, modalidad)

    if df.empty:
        vacia = figura_vacia("Sin datos")
        return (
            "0", "0", "0%", "0%", "--", "$0", "0",
            "--", "--", "--", "--", "--", "--", "--", "--",
            vacia, vacia, vacia, vacia, vacia, vacia, vacia, vacia,
        )

    registros = len(df)
    vulnerables = int(df[COL_PRED].sum())
    pct_vulnerable = vulnerables / registros * 100
    prob_media = df[COL_PROB].mean()
    riesgo_general = nivel_riesgo(prob_media)

    colores_riesgo = {"Bajo": "#22c55e", "Medio": "#eab308", "Alto": "#ef4444"}
    riesgo_html = html.Span(riesgo_general, style={"color": colores_riesgo.get(riesgo_general, "white")})

    monto_total = df["monto"].sum() if "monto" in df.columns else 0
    acciones_total = df["acciones"].sum() if "acciones" in df.columns else 0

    real = df[COL_REAL].astype(int)
    pred = df[COL_PRED].astype(int)
    prob = df[COL_PROB]

    accuracy = accuracy_score(real, pred)
    balanced = balanced_accuracy_score(real, pred)
    precision = precision_score(real, pred, zero_division=0)
    recall = recall_score(real, pred, zero_division=0)
    f1 = f1_score(real, pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(real, pred, labels=[0, 1]).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0

    if real.nunique() > 1:
        auc = roc_auc_score(real, prob)
        pr_auc = average_precision_score(real, prob)
    else:
        auc = np.nan
        pr_auc = np.nan

    fig_prob = px.histogram(
        df,
        x=COL_PROB,
        nbins=35,
        title="Distribución de probabilidad de vulnerabilidad",
        labels={COL_PROB: "Probabilidad de vulnerabilidad"},
    )
    fig_prob.update_yaxes(title="Número de registros")
    fig_prob.add_vline(x=UMBRAL, line_dash="dash", annotation_text=f"Umbral {UMBRAL:.2f}")
    fig_prob = estilo_figura(fig_prob)

    riesgo_df = (
        df["Nivel de riesgo"]
        .value_counts()
        .reindex(["Bajo", "Medio", "Alto"], fill_value=0)
        .reset_index()
    )
    riesgo_df.columns = ["Nivel", "Registros"]
    fig_riesgo = estilo_figura(
        px.bar(riesgo_df, x="Nivel", y="Registros", title="Distribución por nivel de riesgo")
    )

    # Figura fija del Random Forest final: siempre disponible en Railway.
    fig_importancia = FIG_IMPORTANCIA_FINAL

    matriz = np.array([[tn, fp], [fn, tp]])
    fig_confusion = go.Figure(
        data=go.Heatmap(
            z=matriz,
            x=["Predicho: No vulnerable", "Predicho: Vulnerable"],
            y=["Real: No vulnerable", "Real: Vulnerable"],
            text=matriz,
            texttemplate="%{text}",
        )
    )
    fig_confusion.update_layout(title="Matriz de confusión")
    fig_confusion = estilo_figura(fig_confusion)

    if real.nunique() > 1:
        fpr_curve, tpr_curve, _ = roc_curve(real, prob)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr_curve, y=tpr_curve, mode="lines", name=f"ROC-AUC = {auc:.3f}"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash"}, name="Referencia"))
        fig_roc.update_layout(title="Curva ROC", xaxis_title="Tasa de falsos positivos", yaxis_title="Tasa de verdaderos positivos")
        fig_roc = estilo_figura(fig_roc)

        p_curve, r_curve, _ = precision_recall_curve(real, prob)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=r_curve, y=p_curve, mode="lines", name=f"PR-AUC = {pr_auc:.3f}"))
        fig_pr.update_layout(title="Curva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
        fig_pr = estilo_figura(fig_pr)
    else:
        fig_roc = figura_vacia("Curva ROC")
        fig_pr = figura_vacia("Precision-Recall")

    mun = df.groupby("municipio", as_index=False).agg(Registros=(COL_PRED, "size"), Vulnerables=(COL_PRED, "sum"))
    mun["% Vulnerabilidad"] = mun["Vulnerables"] / mun["Registros"] * 100
    mun = mun.sort_values("% Vulnerabilidad").tail(15)
    fig_municipio = px.bar(
        mun,
        x="% Vulnerabilidad",
        y="municipio",
        orientation="h",
        hover_data=["Registros", "Vulnerables"],
        title="Vulnerabilidad predicha por municipio",
    )
    fig_municipio = estilo_figura(fig_municipio, 520)

    org = df.groupby("organismo", as_index=False).agg(Registros=(COL_PRED, "size"), Vulnerables=(COL_PRED, "sum"))
    org["% Vulnerabilidad"] = org["Vulnerables"] / org["Registros"] * 100
    org = org.sort_values("Registros", ascending=False).head(10)
    org["Organismo"] = org["organismo"].apply(nombre_corto)
    org = org.sort_values("% Vulnerabilidad")
    fig_organismo = px.bar(
        org,
        x="% Vulnerabilidad",
        y="Organismo",
        orientation="h",
        hover_data=["Registros", "Vulnerables", "organismo"],
        title="Vulnerabilidad predicha por organismo",
    )
    fig_organismo = estilo_figura(fig_organismo, 520)


    return (
        f"{registros:,}",
        f"{vulnerables:,}",
        f"{pct_vulnerable:.1f}%",
        f"{prob_media * 100:.1f}%",
        riesgo_html,
        "$" + formato_numero(monto_total),
        formato_numero(acciones_total),
        f"{accuracy:.3f}",
        f"{balanced:.3f}",
        f"{precision:.3f}",
        f"{recall:.3f}",
        f"{f1:.3f}",
        f"{auc:.3f}" if pd.notna(auc) else "--",
        f"{pr_auc:.3f}" if pd.notna(pr_auc) else "--",
        f"{fpr_val:.3f}",
        fig_prob,
        fig_riesgo,
        fig_importancia,
        fig_confusion,
        fig_roc,
        fig_pr,
        fig_municipio,
        fig_organismo,
    )


# ============================================================
# 13. CALLBACK MAPA
# ============================================================

@app.callback(
    Output("mapa-vulnerabilidad-cdmx", "figure"),
    Output("ranking-alcaldias", "children"),
    Input("filtro-municipio", "value"),
    Input("filtro-organismo", "value"),
    Input("filtro-tipo", "value"),
    Input("filtro-modalidad", "value"),
)
def actualizar_mapa(municipio, organismo, tipo, modalidad):
    df = filtrar_dataframe(municipio, organismo, tipo, modalidad)

    if df.empty:
        return figura_vacia("Mapa CDMX", "No hay datos con estos filtros."), html.P("Sin datos disponibles.")

    mapa_df = (
        df.groupby(["municipio", "municipio_normalizado"], as_index=False)
        .agg(
            Registros=(COL_PRED, "size"),
            Vulnerables=(COL_PRED, "sum"),
            Probabilidad=(COL_PROB, "mean"),
        )
    )
    mapa_df["Porcentaje"] = mapa_df["Vulnerables"] / mapa_df["Registros"] * 100
    mapa_df["Probabilidad_pct"] = mapa_df["Probabilidad"] * 100

    # Mapa geográfico local: no requiere Mapbox/API key y se ajusta
    # automáticamente a los límites reales de las alcaldías de CDMX.
    fig = px.choropleth(
        mapa_df,
        geojson=geojson_cdmx,
        locations="municipio_normalizado",
        featureidkey="properties.nombre_normalizado",
        color="Porcentaje",
        hover_name="municipio",
        hover_data={
            "municipio_normalizado": False,
            "Registros": True,
            "Vulnerables": True,
            "Porcentaje": ":.2f",
            "Probabilidad_pct": ":.2f",
        },
        labels={
            "Porcentaje": "% Vulnerabilidad",
            "Probabilidad_pct": "Probabilidad media %",
        },
        color_continuous_scale="RdYlGn_r",
        range_color=(0, LIMITE_COLOR_MAPA),
    )

    # Hace que las alcaldías ocupen prácticamente toda el área disponible.
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        projection_type="mercator",
        bgcolor=CARD_COLOR,
    )

    fig.update_traces(
        marker_line_color="#55416f",
        marker_line_width=1.4,
    )

    fig.update_layout(
        title="Vulnerabilidad predicha por alcaldía — 2026",
        template="plotly_white",
        font={"color": TEXTO},
        height=850,
        paper_bgcolor=CARD_COLOR,
        plot_bgcolor=CARD_COLOR,
        geo_bgcolor=CARD_COLOR,
        coloraxis_colorbar={
            "title": "% Vulnerabilidad",
            "thickness": 18,
            "len": 0.70,
        },
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )

    ranking = mapa_df.sort_values(["Porcentaje", "Registros"], ascending=[False, False]).head(5)
    componentes = []

    for posicion, (_, fila) in enumerate(ranking.iterrows(), start=1):
        porcentaje = float(fila["Porcentaje"])
        if porcentaje >= 35:
            color, etiqueta = "#ef4444", "Alto"
        elif porcentaje >= 25:
            color, etiqueta = "#eab308", "Medio"
        else:
            color, etiqueta = "#22c55e", "Bajo"

        componentes.append(
            html.Div(
                [
                    html.Div([
                        html.Span(f"#{posicion}", style={"fontSize": "22px", "fontWeight": "bold", "marginRight": "12px"}),
                        html.Div([
                            html.Div(str(fila["municipio"]), style={"fontWeight": "bold"}),
                            html.Div(
                                f"{porcentaje:.1f}% vulnerable • {int(fila['Registros']):,} registros",
                                style={"color": TEXTO_SECUNDARIO, "fontSize": "13px"},
                            ),
                        ]),
                    ], style={"display": "flex", "alignItems": "center"}),
                    html.Div(etiqueta, style={"color": color, "fontWeight": "bold"}),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                    "backgroundColor": FONDO_SECUNDARIO,
                    "padding": "14px",
                    "borderRadius": "10px",
                    "marginBottom": "10px",
                    "borderLeft": f"5px solid {color}",
                },
            )
        )

    if len(ranking):
        mayor = ranking.iloc[0]
        componentes.insert(
            0,
            html.Div([
                html.Div("Mayor vulnerabilidad", style={"color": TEXTO_SECUNDARIO}),
                html.H2(str(mayor["municipio"])),
                html.H3(f"{mayor['Porcentaje']:.1f}%", style={"color": "#ef4444"}),
            ], style={"marginBottom": "20px", "borderBottom": f"1px solid {BORDE}"}),
        )

    return fig, componentes


# ============================================================
# 15. EJECUTAR
# ============================================================

if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", "8050"))
    app.run(host="0.0.0.0", port=puerto, debug=False)
