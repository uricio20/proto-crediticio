# ============================================================
# MODELO DE VULNERABILIDAD SOCIOECONÓMICA
# CDMX 2022-2026
# ============================================================
#
# ETAPA DE DESARROLLO:
# 2022-2023 -> Entrenamiento
# 2024      -> Validación y selección de:
#              - class_weight
#              - umbral
#
# MODELO FINAL:
# 2022-2024 -> Entrenamiento definitivo
# 2025-2026 -> Prueba final
#
# TARGET:
# 0 = Sin vulnerabilidad identificada
# 1 = Vulnerabilidad potencial
#
# Edad e ingreso generan el target.
# NO se utilizan como predictores.
# ============================================================


# ============================================================
# 1. LIBRERÍAS
# ============================================================

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


warnings.filterwarnings("ignore")

SEMILLA = 42
np.random.seed(SEMILLA)


# ============================================================
# 2. RUTAS
# ============================================================

CARPETA_SCRIPT = Path(__file__).resolve().parent

ARCHIVO_BASE_DEFAULT = (
    CARPETA_SCRIPT
    / "base_maestra_con_mora_contextual_CDMX_2022_2026.csv"
)

CARPETA_SALIDAS = (
    CARPETA_SCRIPT
    / "salidas_modelo"
)

CARPETA_SALIDAS.mkdir(
    exist_ok=True
)


# ============================================================
# 3. ARGUMENTOS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--data",
    type=str,
    default=str(ARCHIVO_BASE_DEFAULT),
    help="Ruta de la base CSV"
)

args = parser.parse_args()

RUTA_BASE = Path(args.data)


# ============================================================
# 4. CARGAR BASE
# ============================================================

print("\n========================================")
print("MODELO DE VULNERABILIDAD")
print("========================================")


if not RUTA_BASE.exists():

    raise FileNotFoundError(
        f"\nNo encontré el archivo:\n{RUTA_BASE}\n"
        "\nColoca el CSV en la misma carpeta del script."
    )


print("\n1) Cargando base...")


df = pd.read_csv(
    RUTA_BASE,
    low_memory=False
)


print(
    "Dimensiones:",
    df.shape
)


# ============================================================
# 5. VALIDAR COLUMNAS
# ============================================================

columnas_necesarias = [

    "año",
    "mes",

    "municipio",
    "organismo",
    "modalidad",
    "destino",
    "tipo",

    "sexo",

    "edad_rango",
    "ingresos_rango",

    "acciones",
    "monto",

    "brecha_sm_uma",
    "monto_promedio_accion_uma"
]


faltantes = [

    columna

    for columna in columnas_necesarias

    if columna not in df.columns

]


if faltantes:

    raise ValueError(
        f"Faltan columnas en la base: {faltantes}"
    )


# ============================================================
# 6. CONVERTIR COLUMNAS NUMÉRICAS
# ============================================================

columnas_numericas_originales = [

    "año",
    "mes",
    "acciones",
    "monto",
    "brecha_sm_uma",
    "monto_promedio_accion_uma"
]


for columna in columnas_numericas_originales:

    df[columna] = pd.to_numeric(
        df[columna],
        errors="coerce"
    )


# ============================================================
# 7. LIMPIEZA
# ============================================================

print("\n2) Limpiando datos...")


modelo = df.copy()


# ------------------------------------------------------------
# Edad válida
# ------------------------------------------------------------

modelo = modelo[
    modelo["edad_rango"].notna()
].copy()


modelo = modelo[

    ~modelo["edad_rango"]
    .astype(str)
    .str.strip()
    .isin([
        "",
        "nan",
        "No disponible"
    ])

].copy()


# ------------------------------------------------------------
# Ingreso válido
# ------------------------------------------------------------

modelo = modelo[
    modelo["ingresos_rango"].notna()
].copy()


modelo = modelo[

    ~modelo["ingresos_rango"]
    .astype(str)
    .str.strip()
    .isin([
        "",
        "nan",
        "No disponible"
    ])

].copy()


# ------------------------------------------------------------
# Acciones positivas
# ------------------------------------------------------------

modelo = modelo[
    modelo["acciones"] > 0
].copy()


print(
    "Registros utilizables:",
    len(modelo)
)


print(
    "\nRegistros por año:"
)

print(
    modelo["año"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 8. CREAR TARGET
# ============================================================

modelo["target_vulnerable"] = (

    (
        modelo["ingresos_rango"]
        == "2.6 o menos"
    )

    |

    (
        modelo["edad_rango"]
        == "60 o más"
    )

).astype(int)


print(
    "\nDistribución del target:"
)

print(
    modelo["target_vulnerable"]
    .value_counts()
)


print(
    "\nPorcentaje vulnerable:",
    round(
        modelo["target_vulnerable"].mean()
        * 100,
        2
    ),
    "%"
)


# ============================================================
# 9. FEATURE ENGINEERING
# ============================================================

modelo["monto_por_accion"] = (
    modelo["monto"]
    /
    modelo["acciones"]
)


modelo["log_monto"] = np.log1p(
    modelo["monto"]
    .clip(lower=0)
)


modelo["log_acciones"] = np.log1p(
    modelo["acciones"]
    .clip(lower=0)
)


modelo["log_monto_por_accion"] = np.log1p(
    modelo["monto_por_accion"]
    .clip(lower=0)
)


modelo["monto_uma_x_brecha"] = (

    modelo["monto_promedio_accion_uma"]

    *

    modelo["brecha_sm_uma"]
)


modelo["acciones_x_brecha"] = (

    modelo["acciones"]

    *

    modelo["brecha_sm_uma"]
)


modelo["flag_monto_cero"] = (
    modelo["monto"] == 0
).astype(int)


modelo.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)


# ============================================================
# 10. VARIABLES PREDICTORAS
# ============================================================

categoricas = [

    "municipio",
    "organismo",
    "modalidad",
    "destino",
    "tipo"
]


numericas = [

    "mes",

    "acciones",
    "monto",

    "brecha_sm_uma",

    "monto_promedio_accion_uma",

    "monto_por_accion",

    "log_monto",
    "log_acciones",
    "log_monto_por_accion",

    "monto_uma_x_brecha",
    "acciones_x_brecha",

    "flag_monto_cero"
]


features = (
    categoricas
    +
    numericas
)


X = modelo[
    features
].copy()


y = modelo[
    "target_vulnerable"
].copy()


# ============================================================
# 11. DIVISIÓN TEMPORAL DE DESARROLLO
# ============================================================
#
# 2022-2023 -> Entrenamiento
# 2024      -> Validación
#
# ============================================================

train_mask = modelo["año"].isin([
    2022,
    2023
])


val_mask = (
    modelo["año"]
    == 2024
)


X_train = X.loc[
    train_mask
].copy()


y_train = y.loc[
    train_mask
].copy()


X_val = X.loc[
    val_mask
].copy()


y_val = y.loc[
    val_mask
].copy()


print(
    "\nTrain 2022-2023:",
    len(X_train)
)

print(
    "Validación 2024:",
    len(X_val)
)


# ============================================================
# 12. PREPROCESADOR
# ============================================================

preprocesador = ColumnTransformer(

    transformers=[

        (
            "cat",

            Pipeline([

                (
                    "imputar",

                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),

                (
                    "onehot",

                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )

            ]),

            categoricas
        ),

        (
            "num",

            Pipeline([

                (
                    "imputar",

                    SimpleImputer(
                        strategy="median"
                    )
                )

            ]),

            numericas
        )

    ]
)


# ============================================================
# 13. TRANSFORMAR TRAIN Y VALIDACIÓN
# ============================================================

print(
    "\n3) Preparando datos..."
)


X_train_proc = preprocesador.fit_transform(
    X_train
)


X_val_proc = preprocesador.transform(
    X_val
)


# ============================================================
# 14. CONFIGURACIONES CLASS_WEIGHT
# ============================================================

configuraciones_peso = {

    "Sin balanceo":
        None,

    "Peso 1.25":
        {0: 1.0, 1: 1.25},

    "Peso 1.50":
        {0: 1.0, 1: 1.50},

    "Peso 1.75":
        {0: 1.0, 1: 1.75},

    "Peso 2.00":
        {0: 1.0, 1: 2.00},

    "Balanced":
        "balanced"
}


# ============================================================
# 15. PESOS TEMPORALES PARA DESARROLLO
# ============================================================
#
# 2022 = 1.00
# 2023 = 1.20
#
# ============================================================

anios_train = modelo.loc[
    train_mask,
    "año"
].values


pesos_temporales_train = np.where(

    anios_train == 2023,

    1.20,

    1.00
)


# ============================================================
# 16. OPTIMIZAR CLASS_WEIGHT + UMBRAL
# ============================================================

print(
    "\n4) Optimizando class_weight + umbral..."
)


resultados_optimizacion = []


for nombre_peso, peso_clase in configuraciones_peso.items():

    print(
        f"   Probando {nombre_peso}..."
    )


    rf_temp = RandomForestClassifier(

        n_estimators=400,

        max_depth=16,

        min_samples_leaf=5,

        max_features="sqrt",

        class_weight=peso_clase,

        random_state=SEMILLA,

        n_jobs=-1
    )


    rf_temp.fit(

        X_train_proc,

        y_train,

        sample_weight=pesos_temporales_train
    )


    prob_temp = rf_temp.predict_proba(
        X_val_proc
    )[:, 1]


    auc_temp = roc_auc_score(
        y_val,
        prob_temp
    )


    pr_auc_temp = average_precision_score(
        y_val,
        prob_temp
    )


    for umbral in np.arange(
        0.20,
        0.81,
        0.01
    ):

        pred_temp = (
            prob_temp >= umbral
        ).astype(int)


        precision = precision_score(
            y_val,
            pred_temp,
            zero_division=0
        )


        recall = recall_score(
            y_val,
            pred_temp,
            zero_division=0
        )


        f1 = f1_score(
            y_val,
            pred_temp,
            zero_division=0
        )


        # F0.5 favorece Precision
        f05 = fbeta_score(
            y_val,
            pred_temp,
            beta=0.5,
            zero_division=0
        )


        resultados_optimizacion.append({

            "configuracion":
                nombre_peso,

            "umbral":
                umbral,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1":
                f1,

            "F0.5":
                f05,

            "ROC-AUC":
                auc_temp,

            "PR-AUC":
                pr_auc_temp
        })


resultados_optimizacion = pd.DataFrame(
    resultados_optimizacion
)


# ============================================================
# 17. SELECCIONAR COMBINACIÓN
# ============================================================
#
# Objetivo inicial:
#
# Precision >= 0.35
# Recall    >= 0.55
#
# ============================================================

candidatos = resultados_optimizacion[

    (
        resultados_optimizacion[
            "Precision"
        ] >= 0.35
    )

    &

    (
        resultados_optimizacion[
            "Recall"
        ] >= 0.55
    )

].copy()


# ------------------------------------------------------------
# Fallback 1
# ------------------------------------------------------------

if len(candidatos) == 0:

    print(
        "\nNo se alcanzó Precision >= 0.35."
    )

    print(
        "Probando Precision >= 0.33..."
    )


    candidatos = resultados_optimizacion[

        (
            resultados_optimizacion[
                "Precision"
            ] >= 0.33
        )

        &

        (
            resultados_optimizacion[
                "Recall"
            ] >= 0.55
        )

    ].copy()


# ------------------------------------------------------------
# Fallback 2
# ------------------------------------------------------------

if len(candidatos) == 0:

    print(
        "Usando mejor F0.5 con Recall >= 0.55."
    )


    candidatos = resultados_optimizacion[

        resultados_optimizacion[
            "Recall"
        ] >= 0.55

    ].copy()


# ============================================================
# 18. MEJOR CONFIGURACIÓN
# ============================================================

mejor_configuracion = candidatos.loc[

    candidatos[
        "F0.5"
    ].idxmax()

]


nombre_peso_final = (
    mejor_configuracion[
        "configuracion"
    ]
)


class_weight_final = (
    configuraciones_peso[
        nombre_peso_final
    ]
)


umbral_final = float(
    mejor_configuracion[
        "umbral"
    ]
)


print(
    "\n======================================"
)

print(
    "MEJOR CONFIGURACIÓN EN 2024"
)

print(
    "======================================"
)


print(
    mejor_configuracion
    .round(3)
)


print(
    "\nClass Weight:",
    class_weight_final
)


print(
    "Umbral:",
    round(
        umbral_final,
        2
    )
)


# ============================================================
# 19. TOP 15 CONFIGURACIONES
# ============================================================

top15 = (

    candidatos

    .sort_values(
        "F0.5",
        ascending=False
    )

    .head(15)

)


print(
    "\nTOP 15 CONFIGURACIONES"
)


print(

    top15[[
        "configuracion",
        "umbral",
        "Precision",
        "Recall",
        "F1",
        "F0.5",
        "ROC-AUC",
        "PR-AUC"
    ]]

    .round(3)

    .to_string(
        index=False
    )

)


# ============================================================
# 20. GUARDAR OPTIMIZACIÓN
# ============================================================

resultados_optimizacion.to_csv(

    CARPETA_SALIDAS
    / "optimizacion_class_weight_umbral.csv",

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 21. GRÁFICA DE UMBRALES PARA LA CONFIGURACIÓN GANADORA
# ============================================================

grafica_umbral = resultados_optimizacion[

    resultados_optimizacion[
        "configuracion"
    ] == nombre_peso_final

].copy()


plt.figure(
    figsize=(10, 6)
)


plt.plot(
    grafica_umbral["umbral"],
    grafica_umbral["Precision"],
    label="Precision"
)


plt.plot(
    grafica_umbral["umbral"],
    grafica_umbral["Recall"],
    label="Recall"
)


plt.plot(
    grafica_umbral["umbral"],
    grafica_umbral["F1"],
    label="F1"
)


plt.axvline(
    umbral_final,
    linestyle="--",
    label=f"Umbral = {umbral_final:.2f}"
)


plt.xlabel(
    "Umbral"
)

plt.ylabel(
    "Métrica"
)

plt.title(
    f"Umbral — {nombre_peso_final}"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    CARPETA_SALIDAS
    / "precision_recall_umbral.png",

    dpi=200,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 22. DIVISIÓN FINAL
# ============================================================
#
# 2022-2024 -> Entrenamiento final
# 2025-2026 -> Prueba final
#
# ============================================================

print(
    "\n5) Preparando modelo definitivo..."
)


train_final_mask = modelo["año"].isin([
    2022,
    2023,
    2024
])


test_final_mask = modelo["año"].isin([
    2025,
    2026
])


X_train_final = X.loc[
    train_final_mask
].copy()


y_train_final = y.loc[
    train_final_mask
].copy()


X_test_final = X.loc[
    test_final_mask
].copy()


y_test_final = y.loc[
    test_final_mask
].copy()


print(
    "Train final:",
    len(X_train_final)
)

print(
    "Test final:",
    len(X_test_final)
)


# ============================================================
# 23. PREPROCESADOR FINAL
# ============================================================

preprocesador_final = clone(
    preprocesador
)


X_train_final_proc = (
    preprocesador_final
    .fit_transform(
        X_train_final
    )
)


X_test_final_proc = (
    preprocesador_final
    .transform(
        X_test_final
    )
)


# ============================================================
# 24. PESOS TEMPORALES FINALES
# ============================================================
#
# 2022 = 1.00
# 2023 = 1.20
# 2024 = 1.50
#
# ============================================================

anios_train_final = modelo.loc[
    train_final_mask,
    "año"
].values


pesos_temporales_final = np.where(

    anios_train_final == 2024,

    1.50,

    np.where(

        anios_train_final == 2023,

        1.20,

        1.00
    )

)


# ============================================================
# 25. ENTRENAR MODELO DEFINITIVO
# ============================================================

print(
    "\n6) Entrenando Random Forest definitivo..."
)


rf_final = RandomForestClassifier(

    n_estimators=500,

    max_depth=16,

    min_samples_leaf=5,

    max_features="sqrt",

    class_weight=class_weight_final,

    random_state=SEMILLA,

    n_jobs=-1
)


rf_final.fit(

    X_train_final_proc,

    y_train_final,

    sample_weight=pesos_temporales_final
)


print(
    "Modelo definitivo entrenado ✅"
)


# ============================================================
# 26. PREDICCIONES
# ============================================================

prob_final = rf_final.predict_proba(
    X_test_final_proc
)[:, 1]


pred_final = (
    prob_final
    >= umbral_final
).astype(int)


# ============================================================
# 27. MÉTRICAS FINALES
# ============================================================

accuracy_final = accuracy_score(
    y_test_final,
    pred_final
)


balanced_final = balanced_accuracy_score(
    y_test_final,
    pred_final
)


precision_final = precision_score(
    y_test_final,
    pred_final,
    zero_division=0
)


recall_final = recall_score(
    y_test_final,
    pred_final,
    zero_division=0
)


f1_final = f1_score(
    y_test_final,
    pred_final,
    zero_division=0
)


f05_final = fbeta_score(
    y_test_final,
    pred_final,
    beta=0.5,
    zero_division=0
)


roc_final = roc_auc_score(
    y_test_final,
    prob_final
)


pr_auc_final = average_precision_score(
    y_test_final,
    prob_final
)


# ============================================================
# 28. MATRIZ NUMÉRICA
# ============================================================

tn, fp, fn, tp = confusion_matrix(

    y_test_final,

    pred_final,

    labels=[
        0,
        1
    ]

).ravel()


fpr_global = (

    fp
    /
    (
        fp
        +
        tn
    )

)


# ============================================================
# 29. MOSTRAR RESULTADOS FINALES
# ============================================================

print(
    "\n======================================"
)

print(
    "RESULTADOS DEFINITIVOS 2025-2026"
)

print(
    "======================================"
)


print(
    "Class Weight:",
    class_weight_final
)


print(
    "Umbral:",
    round(
        umbral_final,
        2
    )
)


print(
    "\nAccuracy:",
    round(
        accuracy_final,
        3
    )
)


print(
    "Balanced Accuracy:",
    round(
        balanced_final,
        3
    )
)


print(
    "Precision:",
    round(
        precision_final,
        3
    )
)


print(
    "Recall:",
    round(
        recall_final,
        3
    )
)


print(
    "F1:",
    round(
        f1_final,
        3
    )
)


print(
    "F0.5:",
    round(
        f05_final,
        3
    )
)


print(
    "ROC-AUC:",
    round(
        roc_final,
        3
    )
)


print(
    "PR-AUC:",
    round(
        pr_auc_final,
        3
    )
)


print(
    "FPR:",
    round(
        fpr_global,
        3
    )
)


print(
    "\nVerdaderos negativos:",
    tn
)


print(
    "Falsos positivos:",
    fp
)


print(
    "Falsos negativos:",
    fn
)


print(
    "Verdaderos positivos:",
    tp
)


# ============================================================
# 30. DATAFRAME DE RESULTADOS
# ============================================================

metricas_finales = pd.DataFrame({

    "Métrica": [

        "Accuracy",

        "Balanced Accuracy",

        "Precision",

        "Recall",

        "F1",

        "F0.5",

        "ROC-AUC",

        "PR-AUC",

        "FPR"
    ],

    "Valor": [

        accuracy_final,

        balanced_final,

        precision_final,

        recall_final,

        f1_final,

        f05_final,

        roc_final,

        pr_auc_final,

        fpr_global
    ]

})


# ============================================================
# 31. MÉTRICAS POR AÑO
# ============================================================

resultado_test = modelo.loc[

    test_final_mask,

    [
        "año",
        "sexo"
    ]

].copy()


resultado_test[
    "real"
] = y_test_final.values


resultado_test[
    "probabilidad"
] = prob_final


resultado_test[
    "prediccion"
] = pred_final


metricas_anuales = []


for anio in sorted(
    resultado_test["año"].unique()
):

    temp = resultado_test[
        resultado_test["año"] == anio
    ]


    tn_a, fp_a, fn_a, tp_a = confusion_matrix(

        temp["real"],

        temp["prediccion"],

        labels=[0, 1]

    ).ravel()


    fpr_anio = (

        fp_a
        /
        (
            fp_a
            +
            tn_a
        )

        if (
            fp_a
            +
            tn_a
        ) > 0

        else np.nan

    )


    metricas_anuales.append({

        "año":
            anio,

        "registros":
            len(temp),

        "Accuracy":

            accuracy_score(
                temp["real"],
                temp["prediccion"]
            ),

        "Balanced Accuracy":

            balanced_accuracy_score(
                temp["real"],
                temp["prediccion"]
            ),

        "Precision":

            precision_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "Recall":

            recall_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "F1":

            f1_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "ROC-AUC":

            roc_auc_score(
                temp["real"],
                temp["probabilidad"]
            ),

        "PR-AUC":

            average_precision_score(
                temp["real"],
                temp["probabilidad"]
            ),

        "FPR":
            fpr_anio
    })


metricas_anuales = pd.DataFrame(
    metricas_anuales
)


print(
    "\nMÉTRICAS POR AÑO"
)


print(

    metricas_anuales
    .round(3)
    .to_string(
        index=False
    )

)


# ============================================================
# 32. AUDITORÍA DE EQUIDAD POR SEXO
# ============================================================

auditoria = resultado_test.copy()


auditoria = auditoria[
    auditoria["sexo"].notna()
].copy()


auditoria = auditoria[

    ~auditoria["sexo"]
    .astype(str)
    .str.strip()
    .isin([
        "",
        "nan",
        "No disponible"
    ])

].copy()


resultados_equidad = []


for grupo in auditoria[
    "sexo"
].unique():

    temp = auditoria[
        auditoria["sexo"] == grupo
    ]


    tn_g, fp_g, fn_g, tp_g = confusion_matrix(

        temp["real"],

        temp["prediccion"],

        labels=[0, 1]

    ).ravel()


    fpr_grupo = (

        fp_g
        /
        (
            fp_g
            +
            tn_g
        )

        if (
            fp_g
            +
            tn_g
        ) > 0

        else np.nan
    )


    auc_grupo = (

        roc_auc_score(
            temp["real"],
            temp["probabilidad"]
        )

        if temp["real"].nunique() > 1

        else np.nan
    )


    resultados_equidad.append({

        "sexo":
            grupo,

        "registros":
            len(temp),

        "Precision":

            precision_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "Recall":

            recall_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "F1":

            f1_score(
                temp["real"],
                temp["prediccion"],
                zero_division=0
            ),

        "ROC-AUC":
            auc_grupo,

        "FPR":
            fpr_grupo
    })


equidad = pd.DataFrame(
    resultados_equidad
)


print(
    "\nAUDITORÍA DE EQUIDAD"
)


print(

    equidad
    .round(3)
    .to_string(
        index=False
    )

)


# ============================================================
# 33. MATRIZ DE CONFUSIÓN
# ============================================================

ConfusionMatrixDisplay.from_predictions(

    y_test_final,

    pred_final,

    display_labels=[
        "Sin vulnerabilidad",
        "Vulnerable"
    ]
)


plt.title(
    f"Matriz de confusión — Umbral {umbral_final:.2f}"
)


plt.tight_layout()


plt.savefig(

    CARPETA_SALIDAS
    / "matriz_confusion.png",

    dpi=200,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 34. CURVA ROC
# ============================================================

RocCurveDisplay.from_predictions(

    y_test_final,

    prob_final,

    name="Random Forest"
)


plt.title(
    "Curva ROC — 2025-2026"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    CARPETA_SALIDAS
    / "curva_roc.png",

    dpi=200,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 35. CURVA PRECISION-RECALL
# ============================================================

PrecisionRecallDisplay.from_predictions(

    y_test_final,

    prob_final,

    name="Random Forest"
)


plt.title(
    "Curva Precision-Recall — 2025-2026"
)


plt.grid(
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    CARPETA_SALIDAS
    / "curva_precision_recall.png",

    dpi=200,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 36. IMPORTANCIA DE VARIABLES
# ============================================================

onehot = (

    preprocesador_final

    .named_transformers_["cat"]

    .named_steps["onehot"]

)


nombres_cat = onehot.get_feature_names_out(
    categoricas
)


nombres_finales = np.concatenate([

    nombres_cat,

    np.array(
        numericas
    )

])


importancias = rf_final.feature_importances_


importancia_df = pd.DataFrame({

    "variable":
        nombres_finales,

    "importancia":
        importancias
})


importancia_df = importancia_df.sort_values(

    "importancia",

    ascending=False
)


top20 = importancia_df.head(
    20
)


grafica = top20.sort_values(
    "importancia"
)


plt.figure(
    figsize=(11, 8)
)


plt.barh(

    grafica["variable"],

    grafica["importancia"]

)


plt.title(
    "Top 20 variables — Random Forest"
)


plt.xlabel(
    "Importancia"
)


plt.tight_layout()


plt.savefig(

    CARPETA_SALIDAS
    / "importancia_variables.png",

    dpi=200,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 37. GUARDAR CSV
# ============================================================

metricas_finales.to_csv(

    CARPETA_SALIDAS
    / "metricas_finales.csv",

    index=False,

    encoding="utf-8-sig"
)


metricas_anuales.to_csv(

    CARPETA_SALIDAS
    / "metricas_por_anio.csv",

    index=False,

    encoding="utf-8-sig"
)


equidad.to_csv(

    CARPETA_SALIDAS
    / "auditoria_equidad.csv",

    index=False,

    encoding="utf-8-sig"
)


importancia_df.to_csv(

    CARPETA_SALIDAS
    / "importancia_variables.csv",

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 38. GUARDAR PREDICCIONES
# ============================================================

predicciones = modelo.loc[
    test_final_mask
].copy()


predicciones[
    "target_real"
] = y_test_final.values


predicciones[
    "probabilidad_vulnerabilidad"
] = prob_final


predicciones[
    "prediccion_vulnerabilidad"
] = pred_final


predicciones.to_csv(

    CARPETA_SALIDAS
    / "predicciones_2025_2026.csv",

    index=False,

    encoding="utf-8-sig"
)


# ============================================================
# 39. GUARDAR MODELO
# ============================================================

modelo_guardado = {

    "preprocesador":
        preprocesador_final,

    "modelo":
        rf_final,

    "umbral":
        umbral_final,

    "class_weight":
        class_weight_final,

    "features":
        features,

    "categoricas":
        categoricas,

    "numericas":
        numericas,

    "pesos_temporales": {
        2022: 1.00,
        2023: 1.20,
        2024: 1.50
    }
}


joblib.dump(

    modelo_guardado,

    CARPETA_SALIDAS
    / "modelo_vulnerabilidad.joblib"
)


# ============================================================
# 40. FINAL
# ============================================================

print(
    "\n======================================"
)

print(
    "PROCESO COMPLETADO ✅"
)

print(
    "======================================"
)


print(
    "\nResultados guardados en:"
)

print(
    CARPETA_SALIDAS
)