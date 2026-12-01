# ============================================================
# MODELO DE VULNERABILIDAD SOCIOECONÓMICA
# SELECCIÓN / ABLACIÓN DE VARIABLES
# CDMX 2022-2026
# ============================================================
#
# DESARROLLO:
#   2022-2023 -> entrenamiento
#   2024      -> selección de:
#                - variables
#                - class_weight
#                - umbral
#
# EVALUACIÓN FINAL:
#   2022-2024 -> reentrenamiento
#   2025-2026 -> prueba final
#
# OBJETIVO:
# mejorar Precision y F1,
# manteniendo Recall >= aproximadamente 0.55
# y sin degradar demasiado ROC-AUC.
#
# IMPORTANTE:
# edad_rango e ingresos_rango crean el target,
# por lo tanto NO se usan como predictores.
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
print("SELECCIÓN DE VARIABLES")
print("========================================")


if not RUTA_BASE.exists():

    raise FileNotFoundError(
        f"\nNo se encontró:\n{RUTA_BASE}\n"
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
    c
    for c in columnas_necesarias
    if c not in df.columns
]


if faltantes:

    raise ValueError(
        f"Faltan columnas: {faltantes}"
    )


# ============================================================
# 6. VARIABLES NUMÉRICAS
# ============================================================

columnas_num = [

    "año",
    "mes",
    "acciones",
    "monto",
    "brecha_sm_uma",
    "monto_promedio_accion_uma"
]


for columna in columnas_num:

    df[columna] = pd.to_numeric(
        df[columna],
        errors="coerce"
    )


# ============================================================
# 7. LIMPIEZA
# ============================================================

print("\n2) Limpiando datos...")


modelo = df.copy()


# Edad válida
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


# Ingreso válido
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


# Acciones positivas
modelo = modelo[
    modelo["acciones"] > 0
].copy()


print(
    "Registros utilizables:",
    len(modelo)
)


print("\nRegistros por año:")

print(
    modelo["año"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 8. TARGET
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
# 10. CONJUNTOS DE VARIABLES A PROBAR
# ============================================================
#
# A = Todas las variables actuales
#
# B = Sin duplicados logarítmicos
#
# C = Variables principales según nuestros análisis previos
#
# D = Sin variables temporales/interacciones
#
# E = Institucional + económico simplificado
#
# ============================================================


feature_sets = {


    # --------------------------------------------------------
    # MODELO A
    # --------------------------------------------------------

    "A_Todas": {

        "categoricas": [

            "municipio",
            "organismo",
            "modalidad",
            "destino",
            "tipo"
        ],

        "numericas": [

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
    },


    # --------------------------------------------------------
    # MODELO B
    # --------------------------------------------------------
    # Quitamos las versiones logarítmicas duplicadas.
    # --------------------------------------------------------

    "B_Sin_logs": {

        "categoricas": [

            "municipio",
            "organismo",
            "modalidad",
            "destino",
            "tipo"
        ],

        "numericas": [

            "mes",

            "acciones",
            "monto",

            "brecha_sm_uma",

            "monto_promedio_accion_uma",

            "monto_por_accion",

            "monto_uma_x_brecha",
            "acciones_x_brecha"
        ]
    },


    # --------------------------------------------------------
    # MODELO C
    # --------------------------------------------------------
    # Variables que ya aparecieron como importantes
    # en Permutation Importance / Random Forest.
    # --------------------------------------------------------

    "C_Principales": {

        "categoricas": [

            "municipio",
            "organismo",
            "modalidad",
            "destino",
            "tipo"
        ],

        "numericas": [

            "mes",

            "acciones",

            "monto",

            "monto_promedio_accion_uma",

            "monto_por_accion"
        ]
    },


    # --------------------------------------------------------
    # MODELO D
    # --------------------------------------------------------
    # Quitamos mes, brecha y todas las interacciones temporales.
    # --------------------------------------------------------

    "D_Sin_temporales": {

        "categoricas": [

            "municipio",
            "organismo",
            "modalidad",
            "destino",
            "tipo"
        ],

        "numericas": [

            "acciones",

            "monto",

            "monto_promedio_accion_uma",

            "monto_por_accion",

            "log_monto_por_accion"
        ]
    },


    # --------------------------------------------------------
    # MODELO E
    # --------------------------------------------------------
    # Modelo mucho más compacto.
    # --------------------------------------------------------

    "E_Compacto": {

        "categoricas": [

            "organismo",
            "tipo",
            "destino",
            "modalidad",
            "municipio"
        ],

        "numericas": [

            "acciones",

            "monto",

            "monto_promedio_accion_uma",

            "monto_por_accion"
        ]
    }

}


# ============================================================
# 11. CLASS WEIGHTS A PROBAR
# ============================================================

class_weights = {

    "Sin_balanceo":
        None,

    "Peso_1.25":
        {0: 1.0, 1: 1.25},

    "Peso_1.50":
        {0: 1.0, 1: 1.50},

    "Peso_1.75":
        {0: 1.0, 1: 1.75},

    "Peso_2.00":
        {0: 1.0, 1: 2.00},

    "Balanced":
        "balanced"
}


# ============================================================
# 12. DIVISIÓN TEMPORAL
# ============================================================

train_mask = modelo["año"].isin([
    2022,
    2023
])


val_mask = (
    modelo["año"] == 2024
)


test_mask = modelo["año"].isin([
    2025,
    2026
])


y = modelo[
    "target_vulnerable"
].copy()


y_train = y.loc[
    train_mask
].copy()


y_val = y.loc[
    val_mask
].copy()


y_test = y.loc[
    test_mask
].copy()


print("\nDivisión temporal:")

print(
    "Train 2022-2023:",
    len(y_train)
)

print(
    "Validación 2024:",
    len(y_val)
)

print(
    "Test 2025-2026:",
    len(y_test)
)


# ============================================================
# 13. PESOS TEMPORALES
# ============================================================

anios_train = modelo.loc[
    train_mask,
    "año"
].values


pesos_temporales = np.where(

    anios_train == 2023,

    1.15,

    1.00
)


# ============================================================
# 14. FUNCIÓN PARA CREAR PREPROCESADOR
# ============================================================

def crear_preprocesador(
    categoricas,
    numericas
):

    return ColumnTransformer(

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
# 15. PROBAR TODOS LOS FEATURE SETS
# ============================================================

print(
    "\n========================================"
)

print(
    "3) SELECCIÓN / ABLACIÓN DE VARIABLES"
)

print(
    "========================================"
)


resultados = []

modelos_cache = {}


for nombre_features, configuracion in feature_sets.items():


    print(
        f"\nProbando conjunto: {nombre_features}"
    )


    categoricas = configuracion[
        "categoricas"
    ]


    numericas = configuracion[
        "numericas"
    ]


    features = (
        categoricas
        +
        numericas
    )


    X = modelo[
        features
    ].copy()


    X_train = X.loc[
        train_mask
    ].copy()


    X_val = X.loc[
        val_mask
    ].copy()


    # --------------------------------------------------------
    # Preprocesar
    # --------------------------------------------------------

    preprocesador = crear_preprocesador(
        categoricas,
        numericas
    )


    X_train_proc = (
        preprocesador
        .fit_transform(
            X_train
        )
    )


    X_val_proc = (
        preprocesador
        .transform(
            X_val
        )
    )


    # --------------------------------------------------------
    # Probar pesos
    # --------------------------------------------------------

    for nombre_peso, peso in class_weights.items():


        print(
            f"   -> {nombre_peso}"
        )


        rf = RandomForestClassifier(

            n_estimators=400,

            max_depth=16,

            min_samples_leaf=5,

            max_features="sqrt",

            class_weight=peso,

            random_state=SEMILLA,

            n_jobs=-1
        )


        rf.fit(

            X_train_proc,

            y_train,

            sample_weight=pesos_temporales
        )


        prob_val = rf.predict_proba(
            X_val_proc
        )[:, 1]


        auc = roc_auc_score(
            y_val,
            prob_val
        )


        pr_auc = average_precision_score(
            y_val,
            prob_val
        )


        # ----------------------------------------------------
        # Buscar mejor umbral para este modelo
        # ----------------------------------------------------

        resultados_umbrales = []


        for umbral in np.arange(
            0.10,
            0.81,
            0.01
        ):


            pred_val = (
                prob_val
                >= umbral
            ).astype(int)


            precision = precision_score(
                y_val,
                pred_val,
                zero_division=0
            )


            recall = recall_score(
                y_val,
                pred_val,
                zero_division=0
            )


            f1 = f1_score(
                y_val,
                pred_val,
                zero_division=0
            )


            f05 = fbeta_score(
                y_val,
                pred_val,
                beta=0.5,
                zero_division=0
            )


            resultados_umbrales.append({

                "umbral":
                    umbral,

                "Precision":
                    precision,

                "Recall":
                    recall,

                "F1":
                    f1,

                "F0.5":
                    f05
            })


        tabla_temp = pd.DataFrame(
            resultados_umbrales
        )


        # ----------------------------------------------------
        # Exigir Recall mínimo
        # ----------------------------------------------------

        candidatos = tabla_temp[

            tabla_temp[
                "Recall"
            ] >= 0.55

        ].copy()


        if len(candidatos) == 0:

            continue


        mejor_umbral = candidatos.loc[

            candidatos[
                "F0.5"
            ].idxmax()

        ]


        resultados.append({

            "feature_set":
                nombre_features,

            "class_weight":
                nombre_peso,

            "umbral":
                mejor_umbral[
                    "umbral"
                ],

            "Precision":
                mejor_umbral[
                    "Precision"
                ],

            "Recall":
                mejor_umbral[
                    "Recall"
                ],

            "F1":
                mejor_umbral[
                    "F1"
                ],

            "F0.5":
                mejor_umbral[
                    "F0.5"
                ],

            "ROC-AUC":
                auc,

            "PR-AUC":
                pr_auc
        })


        # Guardamos modelo temporal
        clave = (
            nombre_features,
            nombre_peso
        )


        modelos_cache[
            clave
        ] = {

            "modelo":
                rf,

            "preprocesador":
                preprocesador,

            "categoricas":
                categoricas,

            "numericas":
                numericas,

            "features":
                features
        }


# ============================================================
# 16. TABLA COMPLETA DE RESULTADOS
# ============================================================

resultados = pd.DataFrame(
    resultados
)


resultados.to_csv(

    CARPETA_SALIDAS
    / "comparacion_ablacion_variables.csv",

    index=False,

    encoding="utf-8-sig"
)


print(
    "\n========================================"
)

print(
    "RESULTADOS DE VALIDACIÓN 2024"
)

print(
    "========================================"
)


print(

    resultados
    .sort_values(
        "ROC-AUC",
        ascending=False
    )
    .head(20)
    .round(3)
    .to_string(
        index=False
    )

)


# ============================================================
# 17. SELECCIÓN DEL MODELO
# ============================================================
#
# Primero conservamos modelos cuyo AUC esté a máximo
# 0.01 del mejor AUC encontrado.
#
# Después elegimos el mayor F0.5.
#
# Esto evita subir Precision destruyendo la capacidad
# discriminante del modelo.
#
# ============================================================


mejor_auc = resultados[
    "ROC-AUC"
].max()


candidatos_finales = resultados[

    resultados[
        "ROC-AUC"
    ] >= (
        mejor_auc
        - 0.01
    )

].copy()


# Preferimos al menos Precision >= 0.30
candidatos_precision = candidatos_finales[

    candidatos_finales[
        "Precision"
    ] >= 0.30

].copy()


if len(
    candidatos_precision
) > 0:

    candidatos_finales = (
        candidatos_precision
    )


mejor_modelo = candidatos_finales.loc[

    candidatos_finales[
        "F0.5"
    ].idxmax()

]


# ============================================================
# MOSTRAR MEJOR CONFIGURACIÓN SIN ERROR
# ============================================================

print(
    "\n========================================"
)

print(
    "MEJOR CONFIGURACIÓN"
)

print(
    "========================================"
)


print(
    "Feature Set:",
    mejor_modelo["feature_set"]
)

print(
    "Class Weight:",
    mejor_modelo["class_weight"]
)

print(
    "Umbral:",
    round(
        float(mejor_modelo["umbral"]),
        3
    )
)

print(
    "Precision:",
    round(
        float(mejor_modelo["Precision"]),
        3
    )
)

print(
    "Recall:",
    round(
        float(mejor_modelo["Recall"]),
        3
    )
)

print(
    "F1:",
    round(
        float(mejor_modelo["F1"]),
        3
    )
)

print(
    "F0.5:",
    round(
        float(mejor_modelo["F0.5"]),
        3
    )
)

print(
    "ROC-AUC:",
    round(
        float(mejor_modelo["ROC-AUC"]),
        3
    )
)

print(
    "PR-AUC:",
    round(
        float(mejor_modelo["PR-AUC"]),
        3
    )
)

nombre_features_final = (
    mejor_modelo[
        "feature_set"
    ]
)


nombre_peso_final = (
    mejor_modelo[
        "class_weight"
    ]
)


umbral_final = float(

    mejor_modelo[
        "umbral"
    ]

)


class_weight_final = (

    class_weights[
        nombre_peso_final
    ]

)


config_features_final = (

    feature_sets[
        nombre_features_final
    ]

)


categoricas_final = (

    config_features_final[
        "categoricas"
    ]

)


numericas_final = (

    config_features_final[
        "numericas"
    ]

)


features_final = (

    categoricas_final
    +
    numericas_final
)


print(
    "\nVariables elegidas:"
)


for variable in features_final:

    print(
        "-",
        variable
    )


# ============================================================
# 18. REENTRENAMIENTO 2022-2024
# ============================================================

print(
    "\n4) Reentrenando modelo final con 2022-2024..."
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


X_final = modelo[
    features_final
].copy()


X_train_final = X_final.loc[
    train_final_mask
].copy()


y_train_final = y.loc[
    train_final_mask
].copy()


X_test_final = X_final.loc[
    test_final_mask
].copy()


y_test_final = y.loc[
    test_final_mask
].copy()


# ============================================================
# 19. PREPROCESADOR DEFINITIVO
# ============================================================

preprocesador_final = crear_preprocesador(

    categoricas_final,

    numericas_final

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
# 20. PESOS TEMPORALES FINALES
# ============================================================

anios_train_final = modelo.loc[
    train_final_mask,
    "año"
].values


pesos_temporales_final = np.where(

    anios_train_final == 2024,

    1.30,

    np.where(

        anios_train_final == 2023,

        1.15,

        1.00
    )

)


# ============================================================
# 21. ENTRENAR RANDOM FOREST DEFINITIVO
# ============================================================

rf_final = RandomForestClassifier(

    n_estimators=500,

    max_depth=16,

    min_samples_leaf=5,

    max_features="sqrt",

    class_weight=
        class_weight_final,

    random_state=
        SEMILLA,

    n_jobs=-1
)


rf_final.fit(

    X_train_final_proc,

    y_train_final,

    sample_weight=
        pesos_temporales_final
)


# ============================================================
# 22. PREDICCIONES FINALES
# ============================================================

prob_final = rf_final.predict_proba(

    X_test_final_proc

)[:, 1]


pred_final = (

    prob_final
    >= umbral_final

).astype(int)


# ============================================================
# 23. MÉTRICAS FINALES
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


tn, fp, fn, tp = confusion_matrix(

    y_test_final,

    pred_final,

    labels=[
        0,
        1
    ]

).ravel()


fpr_final = (

    fp
    /
    (
        fp
        +
        tn
    )

)


# ============================================================
# 24. MOSTRAR MÉTRICAS
# ============================================================

print(
    "\n========================================"
)

print(
    "RESULTADOS FINALES 2025-2026"
)

print(
    "========================================"
)


print(
    "Feature Set:",
    nombre_features_final
)


print(
    "Class Weight:",
    class_weight_final
)


print(
    "Umbral:",
    round(
        umbral_final,
        3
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
        fpr_final,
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
# 25. MÉTRICAS POR AÑO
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
    resultado_test[
        "año"
    ].unique()
):


    temp = resultado_test[
        resultado_test[
            "año"
        ]
        == anio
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
# 26. AUDITORÍA DE EQUIDAD
# ============================================================

auditoria = resultado_test.copy()


auditoria = auditoria[
    auditoria[
        "sexo"
    ].notna()
].copy()


auditoria = auditoria[

    ~auditoria[
        "sexo"
    ]
    .astype(str)
    .str.strip()
    .isin([
        "",
        "nan",
        "No disponible"
    ])

].copy()


equidad_lista = []


for grupo in auditoria[
    "sexo"
].unique():


    temp = auditoria[
        auditoria[
            "sexo"
        ]
        == grupo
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

    )


    equidad_lista.append({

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

            roc_auc_score(
                temp["real"],
                temp["probabilidad"]
            ),

        "FPR":
            fpr_grupo
    })


equidad = pd.DataFrame(
    equidad_lista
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
# 27. MATRIZ DE CONFUSIÓN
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
# 28. CURVA ROC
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
# 29. PRECISION-RECALL
# ============================================================

PrecisionRecallDisplay.from_predictions(

    y_test_final,

    prob_final,

    name="Random Forest"
)


plt.title(
    "Curva Precision-Recall"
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
# 30. IMPORTANCIA DE VARIABLES
# ============================================================

onehot = (

    preprocesador_final
    .named_transformers_["cat"]
    .named_steps["onehot"]

)


nombres_cat = onehot.get_feature_names_out(
    categoricas_final
)


nombres_variables = np.concatenate([

    nombres_cat,

    np.array(
        numericas_final
    )

])


importancia_df = pd.DataFrame({

    "variable":
        nombres_variables,

    "importancia":
        rf_final.feature_importances_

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

    grafica[
        "variable"
    ],

    grafica[
        "importancia"
    ]

)


plt.title(
    "Top 20 variables — Modelo seleccionado"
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
# 31. GUARDAR MÉTRICAS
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
        fpr_final
    ]

})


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
# 32. GUARDAR PREDICCIONES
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
# 33. GUARDAR MODELO
# ============================================================

modelo_guardado = {

    "preprocesador":
        preprocesador_final,

    "modelo":
        rf_final,

    "umbral":
        umbral_final,

    "feature_set":
        nombre_features_final,

    "features":
        features_final,

    "categoricas":
        categoricas_final,

    "numericas":
        numericas_final,

    "class_weight":
        class_weight_final

}


joblib.dump(

    modelo_guardado,

    CARPETA_SALIDAS
    / "modelo_vulnerabilidad.joblib"
)


# ============================================================
# 34. FINAL
# ============================================================

print(
    "\n========================================"
)

print(
    "PROCESO COMPLETADO ✅"
)

print(
    "========================================"
)


print(
    "\nResultados guardados en:"
)


print(
    CARPETA_SALIDAS
)