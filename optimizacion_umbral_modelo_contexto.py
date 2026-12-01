# ============================================================
# OPTIMIZACIÓN FINAL DEL UMBRAL
# MODELO B — CON CONTEXTO DE CRÉDITO
# ============================================================
#
# Train:      2023-2024
# Validación: 2025  -> AQUÍ se elige el umbral
# Test final: 2026  -> SOLO se evalúa al final
#
# Objetivo:
# - Mantener Recall alto
# - Mejorar Precision/F1
# - Reducir falsos positivos
# - No optimizar usando 2026
# ============================================================

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
    confusion_matrix
)

warnings.filterwarnings("ignore")

SEMILLA = 42
np.random.seed(SEMILLA)

# ============================================================
# 1. RUTAS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ARCHIVO = (
    BASE_DIR
    / "base_maestra_contexto_credito_vivienda_CDMX_2022_2026.csv"
)

SALIDAS = (
    BASE_DIR
    / "optimizacion_umbral_contexto"
)

SALIDAS.mkdir(
    exist_ok=True
)

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No se encontró:\n{ARCHIVO}\n\n"
        "Coloca este script junto a la base integrada."
    )

# ============================================================
# 2. CARGAR BASE
# ============================================================

print("\n==============================================")
print("OPTIMIZACIÓN FINAL — MODELO CON CONTEXTO")
print("==============================================")

df = pd.read_csv(
    ARCHIVO,
    low_memory=False
)

print("\nBase cargada:", df.shape)

# ============================================================
# 3. CONVERTIR COLUMNAS NUMÉRICAS
# ============================================================

numericas_posibles = [
    "año",
    "mes",
    "acciones",
    "monto",
    "monto_promedio_accion_uma",

    "ctx_prev_credito_promedio",
    "ctx_prev_enganche_promedio",
    "ctx_prev_saldo_promedio",
    "ctx_prev_plazo_promedio_meses",
    "ctx_prev_cobertura_promedio_pct",
    "ctx_prev_ratio_saldo_credito",
    "ctx_prev_ratio_enganche_credito"
]

for col in numericas_posibles:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

# ============================================================
# 4. LIMPIEZA
# ============================================================

modelo = df.copy()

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

modelo = modelo[
    modelo["acciones"] > 0
].copy()

# ============================================================
# 5. TARGET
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

# edad_rango e ingresos_rango NO entran como predictores.

# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

modelo["monto_por_accion"] = (
    modelo["monto"]
    /
    modelo["acciones"]
)

modelo.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

# ============================================================
# 7. VARIABLES DEL MODELO B
# ============================================================

categoricas = [
    "municipio",
    "organismo",
    "modalidad",
    "destino",
    "tipo"
]

numericas_base = [
    "mes",
    "acciones",
    "monto",
    "monto_promedio_accion_uma",
    "monto_por_accion"
]

contexto_credito = [
    "ctx_prev_credito_promedio",
    "ctx_prev_enganche_promedio",
    "ctx_prev_saldo_promedio",
    "ctx_prev_plazo_promedio_meses",
    "ctx_prev_cobertura_promedio_pct",
    "ctx_prev_ratio_saldo_credito",
    "ctx_prev_ratio_enganche_credito"
]

numericas = (
    numericas_base
    +
    contexto_credito
)

features = (
    categoricas
    +
    numericas
)

faltantes = [
    c for c in features
    if c not in modelo.columns
]

if faltantes:

    raise ValueError(
        f"Faltan columnas requeridas: {faltantes}"
    )

# ============================================================
# 8. DIVISIÓN TEMPORAL
# ============================================================

train_mask = modelo["año"].isin([
    2023,
    2024
])

val_mask = (
    modelo["año"] == 2025
)

test_mask = (
    modelo["año"] == 2026
)

X = modelo[
    features
].copy()

y = modelo[
    "target_vulnerable"
].copy()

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

X_test = X.loc[
    test_mask
].copy()

y_test = y.loc[
    test_mask
].copy()

print("\nDivisión temporal:")
print("Train 2023-2024:", len(X_train))
print("Validación 2025:", len(X_val))
print("Test final 2026:", len(X_test))

# ============================================================
# 9. PREPROCESAMIENTO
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

print("\nTransformando datos...")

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

X_test_proc = (
    preprocesador
    .transform(
        X_test
    )
)

# ============================================================
# 10. PESOS TEMPORALES
# ============================================================

anios_train = modelo.loc[
    train_mask,
    "año"
].values

pesos_train = np.where(
    anios_train == 2024,
    1.15,
    1.00
)

# ============================================================
# 11. ENTRENAR RANDOM FOREST
# ============================================================

print("\nEntrenando modelo B...")

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=16,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight=None,
    random_state=SEMILLA,
    n_jobs=-1
)

rf.fit(
    X_train_proc,
    y_train,
    sample_weight=pesos_train
)

# ============================================================
# 12. PROBABILIDADES VALIDACIÓN 2025
# ============================================================

prob_val = rf.predict_proba(
    X_val_proc
)[:, 1]

roc_val = roc_auc_score(
    y_val,
    prob_val
)

pr_val = average_precision_score(
    y_val,
    prob_val
)

print("\nROC-AUC validación 2025:", round(roc_val, 4))
print("PR-AUC validación 2025:", round(pr_val, 4))

# ============================================================
# 13. PROBAR UMBRALES SOLO EN VALIDACIÓN 2025
# ============================================================
#
# Se explora un rango más fino alrededor de 0.26.
#
# ============================================================

filas = []

for umbral in np.arange(
    0.22,
    0.351,
    0.005
):

    pred_val = (
        prob_val >= umbral
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        pred_val,
        labels=[0, 1]
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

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

    # Score de compromiso:
    # da prioridad a F1 y F0.5,
    # pero penaliza falsos positivos.
    score_compromiso = (
        0.45 * f1
        +
        0.35 * f05
        +
        0.20 * recall
        -
        0.15 * fpr
    )

    filas.append({

        "Umbral":
            round(float(umbral), 3),

        "Accuracy":
            accuracy_score(
                y_val,
                pred_val
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_val,
                pred_val
            ),

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "F0.5":
            f05,

        "FPR":
            fpr,

        "Score_compromiso":
            score_compromiso,

        "TN":
            tn,

        "FP":
            fp,

        "FN":
            fn,

        "TP":
            tp
    })

tabla = pd.DataFrame(
    filas
)

# ============================================================
# 14. REGLAS DE SELECCIÓN
# ============================================================
#
# Prioridad:
#
# 1) Recall >= 0.60
# 2) Precision >= 0.33
# 3) FPR <= 0.25
#
# Si no hay ninguno:
# Recall >= 0.60 y Precision >= 0.33.
#
# Si tampoco hay:
# Recall >= 0.58.
#
# Dentro del conjunto válido elegimos el mejor Score_compromiso.
#
# ============================================================

candidatos_1 = tabla[
    (
        tabla["Recall"] >= 0.60
    )
    &
    (
        tabla["Precision"] >= 0.33
    )
    &
    (
        tabla["FPR"] <= 0.25
    )
].copy()

if len(candidatos_1) > 0:

    candidatos = candidatos_1

    criterio = (
        "Recall >= 0.60, Precision >= 0.33 y FPR <= 0.25"
    )

else:

    candidatos_2 = tabla[
        (
            tabla["Recall"] >= 0.60
        )
        &
        (
            tabla["Precision"] >= 0.33
        )
    ].copy()

    if len(candidatos_2) > 0:

        candidatos = candidatos_2

        criterio = (
            "Recall >= 0.60 y Precision >= 0.33"
        )

    else:

        candidatos = tabla[
            tabla["Recall"] >= 0.58
        ].copy()

        criterio = (
            "Recall >= 0.58"
        )

mejor = candidatos.loc[
    candidatos[
        "Score_compromiso"
    ].idxmax()
]

UMBRAL_FINAL = float(
    mejor["Umbral"]
)

# ============================================================
# 15. MOSTRAR TOP UMBRALES
# ============================================================

print("\n==============================================")
print("TOP 10 UMBRALES — VALIDACIÓN 2025")
print("==============================================")

top10 = (
    candidatos
    .sort_values(
        "Score_compromiso",
        ascending=False
    )
    .head(10)
)

print(
    top10[
        [
            "Umbral",
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "F1",
            "F0.5",
            "FPR",
            "Score_compromiso"
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)

print("\nCriterio utilizado:")
print(criterio)

print("\n==============================================")
print("UMBRAL SELECCIONADO")
print("==============================================")

print(
    mejor[
        [
            "Umbral",
            "Precision",
            "Recall",
            "F1",
            "F0.5",
            "FPR",
            "Score_compromiso"
        ]
    ]
    .round(4)
    .to_string()
)

# ============================================================
# 16. GUARDAR TABLA COMPLETA DE VALIDACIÓN
# ============================================================

tabla.to_csv(
    SALIDAS
    / "evaluacion_umbrales_validacion_2025.csv",

    index=False,

    encoding="utf-8-sig"
)

top10.to_csv(
    SALIDAS
    / "top10_umbrales_validacion_2025.csv",

    index=False,

    encoding="utf-8-sig"
)

# ============================================================
# 17. TEST FINAL 2026 — SOLO UNA VEZ
# ============================================================

prob_test = rf.predict_proba(
    X_test_proc
)[:, 1]

pred_test = (
    prob_test >= UMBRAL_FINAL
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    pred_test,
    labels=[0, 1]
).ravel()

fpr_test = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else np.nan
)

resultados_test = {

    "Umbral":
        UMBRAL_FINAL,

    "Accuracy":
        accuracy_score(
            y_test,
            pred_test
        ),

    "Balanced Accuracy":
        balanced_accuracy_score(
            y_test,
            pred_test
        ),

    "Precision":
        precision_score(
            y_test,
            pred_test,
            zero_division=0
        ),

    "Recall":
        recall_score(
            y_test,
            pred_test,
            zero_division=0
        ),

    "F1":
        f1_score(
            y_test,
            pred_test,
            zero_division=0
        ),

    "F0.5":
        fbeta_score(
            y_test,
            pred_test,
            beta=0.5,
            zero_division=0
        ),

    "ROC-AUC":
        roc_auc_score(
            y_test,
            prob_test
        ),

    "PR-AUC":
        average_precision_score(
            y_test,
            prob_test
        ),

    "FPR":
        fpr_test,

    "TN":
        tn,

    "FP":
        fp,

    "FN":
        fn,

    "TP":
        tp
}

print("\n")
print("==============================================")
print("RESULTADOS FINALES — TEST 2026")
print("==============================================")

for k in [
    "Umbral",
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1",
    "F0.5",
    "ROC-AUC",
    "PR-AUC",
    "FPR"
]:

    print(
        f"{k}: {resultados_test[k]:.4f}"
    )

print(
    f"\nTN={tn} | FP={fp} | FN={fn} | TP={tp}"
)

# ============================================================
# 18. COMPARAR CONTRA UMBRAL ANTERIOR 0.26
# ============================================================

pred_anterior = (
    prob_test >= 0.26
).astype(int)

tn_a, fp_a, fn_a, tp_a = confusion_matrix(
    y_test,
    pred_anterior,
    labels=[0, 1]
).ravel()

fpr_anterior = (
    fp_a / (fp_a + tn_a)
)

comparacion = pd.DataFrame([
    {
        "Configuracion":
            "Umbral anterior 0.26",

        "Umbral":
            0.26,

        "Accuracy":
            accuracy_score(
                y_test,
                pred_anterior
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_test,
                pred_anterior
            ),

        "Precision":
            precision_score(
                y_test,
                pred_anterior,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_test,
                pred_anterior,
                zero_division=0
            ),

        "F1":
            f1_score(
                y_test,
                pred_anterior,
                zero_division=0
            ),

        "F0.5":
            fbeta_score(
                y_test,
                pred_anterior,
                beta=0.5,
                zero_division=0
            ),

        "ROC-AUC":
            roc_auc_score(
                y_test,
                prob_test
            ),

        "PR-AUC":
            average_precision_score(
                y_test,
                prob_test
            ),

        "FPR":
            fpr_anterior
    },

    {
        "Configuracion":
            "Umbral optimizado",

        **{
            k: resultados_test[k]
            for k in [
                "Umbral",
                "Accuracy",
                "Balanced Accuracy",
                "Precision",
                "Recall",
                "F1",
                "F0.5",
                "ROC-AUC",
                "PR-AUC",
                "FPR"
            ]
        }
    }
])

print("\n")
print("==============================================")
print("ANTES VS UMBRAL OPTIMIZADO — 2026")
print("==============================================")

print(
    comparacion
    .round(4)
    .to_string(
        index=False
    )
)

comparacion.to_csv(
    SALIDAS
    / "comparacion_umbral_anterior_vs_optimizado_2026.csv",

    index=False,

    encoding="utf-8-sig"
)

# ============================================================
# 19. GUARDAR PREDICCIONES FINALES
# ============================================================

predicciones = modelo.loc[
    test_mask
].copy()

predicciones[
    "target_real"
] = y_test.values

predicciones[
    "probabilidad_vulnerabilidad"
] = prob_test

predicciones[
    "prediccion_vulnerabilidad"
] = pred_test

predicciones.to_csv(
    SALIDAS
    / "predicciones_finales_2026.csv",

    index=False,

    encoding="utf-8-sig"
)

# ============================================================
# 20. GUARDAR MODELO DEFINITIVO
# ============================================================

modelo_final = {

    "preprocesador":
        preprocesador,

    "modelo":
        rf,

    "umbral":
        UMBRAL_FINAL,

    "features":
        features,

    "categoricas":
        categoricas,

    "numericas":
        numericas,

    "contexto_credito":
        contexto_credito,

    "train_years":
        [2023, 2024],

    "validation_year":
        2025,

    "test_year":
        2026
}

joblib.dump(
    modelo_final,

    SALIDAS
    / "modelo_vulnerabilidad_definitivo.joblib"
)

# ============================================================
# 21. GRÁFICA UMBRAL vs MÉTRICAS — VALIDACIÓN
# ============================================================

plt.figure(
    figsize=(11, 7)
)

plt.plot(
    tabla["Umbral"],
    tabla["Precision"],
    marker="o",
    markersize=3,
    label="Precision"
)

plt.plot(
    tabla["Umbral"],
    tabla["Recall"],
    marker="o",
    markersize=3,
    label="Recall"
)

plt.plot(
    tabla["Umbral"],
    tabla["F1"],
    marker="o",
    markersize=3,
    label="F1"
)

plt.plot(
    tabla["Umbral"],
    tabla["FPR"],
    marker="o",
    markersize=3,
    label="FPR"
)

plt.axvline(
    UMBRAL_FINAL,
    linestyle="--",
    label=f"Elegido = {UMBRAL_FINAL:.3f}"
)

plt.title(
    "Optimización del umbral — Validación 2025"
)

plt.xlabel(
    "Umbral"
)

plt.ylabel(
    "Valor"
)

plt.ylim(
    0,
    1
)

plt.grid(
    alpha=0.25
)

plt.legend()

plt.tight_layout()

plt.savefig(
    SALIDAS
    / "optimizacion_umbral_validacion_2025.png",

    dpi=200,

    bbox_inches="tight"
)

plt.close()

print("\n")
print("==============================================")
print("PROCESO COMPLETADO ✅")
print("==============================================")

print(
    "\nModelo definitivo guardado en:"
)

print(
    SALIDAS
    / "modelo_vulnerabilidad_definitivo.joblib"
)

print(
    "\nArchivos guardados en:"
)

print(
    SALIDAS
)
