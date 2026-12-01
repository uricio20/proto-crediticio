# ============================================================
# MODELO DE VULNERABILIDAD CON CONTEXTO DE CREDITO A VIVIENDA
# ============================================================
#
# Base:
# base_maestra_contexto_credito_vivienda_CDMX_2022_2026.csv
#
# Esquema temporal:
# 2023-2024 -> entrenamiento
# 2025      -> validacion / seleccion de umbral
# 2026      -> prueba final
#
# El contexto es rezagado:
# 2023 usa 2022, 2024 usa 2023, 2025 usa 2024, 2026 usa 2025.
#
# Target:
# 1 = ingresos_rango == "2.6 o menos" O edad_rango == "60 o más"
#
# Edad e ingreso NO se usan como predictores.
# ============================================================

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
# 1. RUTAS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ARCHIVO_BASE = (
    BASE_DIR
    / "base_maestra_contexto_credito_vivienda_CDMX_2022_2026.csv"
)

SALIDAS = (
    BASE_DIR
    / "salidas_modelo_contexto"
)

SALIDAS.mkdir(exist_ok=True)

if not ARCHIVO_BASE.exists():
    raise FileNotFoundError(
        f"No se encontró:\n{ARCHIVO_BASE}\n"
        "Coloca la base integrada en la misma carpeta del script."
    )

# ============================================================
# 2. CARGAR BASE
# ============================================================

print("\n============================================")
print("MODELO CON CONTEXTO DE CREDITO A VIVIENDA")
print("============================================")

print("\n1) Cargando base...")

df = pd.read_csv(
    ARCHIVO_BASE,
    low_memory=False
)

print("Dimensiones originales:", df.shape)

# ============================================================
# 3. ASEGURAR NUMERICAS
# ============================================================

columnas_numericas = [
    "año",
    "mes",
    "acciones",
    "monto",
    "monto_promedio_accion_uma",
]

contexto_credito = [
    "ctx_prev_credito_promedio",
    "ctx_prev_enganche_promedio",
    "ctx_prev_saldo_promedio",
    "ctx_prev_plazo_promedio_meses",
    "ctx_prev_cobertura_promedio_pct",
    "ctx_prev_ratio_saldo_credito",
    "ctx_prev_ratio_enganche_credito",
]

for col in columnas_numericas + contexto_credito:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

# ============================================================
# 4. LIMPIEZA
# ============================================================

print("\n2) Limpiando datos...")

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

print("Registros utilizables:", len(modelo))

print("\nRegistros por año:")
print(
    modelo["año"]
    .value_counts()
    .sort_index()
)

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

print(
    "\nPorcentaje vulnerable:",
    round(
        modelo["target_vulnerable"].mean() * 100,
        2
    ),
    "%"
)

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
# 7. VARIABLES DEL MODELO
# ============================================================
#
# Partimos del conjunto C_Principales que fue el mejor modelo
# anterior y agregamos solo el bloque contextual que mejor
# funcionó en validación: estructura del crédito.
#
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
        f"Faltan variables requeridas: {faltantes}"
    )

X = modelo[features].copy()
y = modelo["target_vulnerable"].copy()

# ============================================================
# 8. DIVISION TEMPORAL
# ============================================================
#
# No usamos 2022 porque no existe contexto rezagado 2021.
#
# 2023-2024 -> entrenamiento
# 2025      -> validacion
# 2026      -> test final
#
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
# 9. PREPROCESADOR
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

print("\n3) Transformando datos...")

X_train_proc = preprocesador.fit_transform(
    X_train
)

X_val_proc = preprocesador.transform(
    X_val
)

X_test_proc = preprocesador.transform(
    X_test
)

# ============================================================
# 10. PESOS TEMPORALES
# ============================================================

anios_train = modelo.loc[
    train_mask,
    "año"
].values

pesos_temporales = np.where(
    anios_train == 2024,
    1.15,
    1.00
)

# ============================================================
# 11. RANDOM FOREST
# ============================================================

print("\n4) Entrenando Random Forest...")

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
    sample_weight=pesos_temporales
)

# ============================================================
# 12. VALIDACION 2025
# ============================================================

prob_val = rf.predict_proba(
    X_val_proc
)[:, 1]

auc_val = roc_auc_score(
    y_val,
    prob_val
)

pr_auc_val = average_precision_score(
    y_val,
    prob_val
)

print(
    "\nROC-AUC validación 2025:",
    round(auc_val, 4)
)

print(
    "PR-AUC validación 2025:",
    round(pr_auc_val, 4)
)

# ============================================================
# 13. BUSCAR UMBRAL
# ============================================================
#
# Como el objetivo actual es subir Precision y reducir falsos
# positivos, pedimos:
#
# Precision >= 0.36
# Recall    >= 0.50
#
# Si no existe una combinación así, usamos el mejor F0.5
# manteniendo Recall >= 0.50.
#
# ============================================================

resultados_umbral = []

for umbral in np.arange(
    0.10,
    0.61,
    0.01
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

    resultados_umbral.append({
        "umbral": umbral,
        "Precision": precision_score(
            y_val,
            pred_val,
            zero_division=0
        ),
        "Recall": recall_score(
            y_val,
            pred_val,
            zero_division=0
        ),
        "F1": f1_score(
            y_val,
            pred_val,
            zero_division=0
        ),
        "F0.5": fbeta_score(
            y_val,
            pred_val,
            beta=0.5,
            zero_division=0
        ),
        "FPR": fpr
    })

tabla_umbrales = pd.DataFrame(
    resultados_umbral
)

candidatos = tabla_umbrales[
    (
        tabla_umbrales["Precision"] >= 0.36
    )
    &
    (
        tabla_umbrales["Recall"] >= 0.50
    )
].copy()

if len(candidatos) == 0:
    candidatos = tabla_umbrales[
        tabla_umbrales["Recall"] >= 0.50
    ].copy()

mejor_umbral = candidatos.loc[
    candidatos["F0.5"].idxmax()
]

umbral_final = float(
    mejor_umbral["umbral"]
)

print("\nMejor umbral en 2025:")
print(
    mejor_umbral.round(3)
)

print(
    "\nUmbral final:",
    round(umbral_final, 2)
)

tabla_umbrales.to_csv(
    SALIDAS / "comparacion_umbrales_2025.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 14. TEST FINAL 2026
# ============================================================

print("\n5) Evaluando 2026...")

prob_test = rf.predict_proba(
    X_test_proc
)[:, 1]

pred_test = (
    prob_test >= umbral_final
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    pred_test,
    labels=[0, 1]
).ravel()

fpr_final = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else np.nan
)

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
        accuracy_score(
            y_test,
            pred_test
        ),
        balanced_accuracy_score(
            y_test,
            pred_test
        ),
        precision_score(
            y_test,
            pred_test,
            zero_division=0
        ),
        recall_score(
            y_test,
            pred_test,
            zero_division=0
        ),
        f1_score(
            y_test,
            pred_test,
            zero_division=0
        ),
        fbeta_score(
            y_test,
            pred_test,
            beta=0.5,
            zero_division=0
        ),
        roc_auc_score(
            y_test,
            prob_test
        ),
        average_precision_score(
            y_test,
            prob_test
        ),
        fpr_final
    ]
})

print("\n============================================")
print("RESULTADOS FINALES 2026")
print("============================================")

print(
    metricas_finales
    .round(3)
    .to_string(
        index=False
    )
)

print("\nMatriz numérica:")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

metricas_finales.to_csv(
    SALIDAS / "metricas_finales_2026.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 15. PREDICCIONES 2026
# ============================================================

predicciones_2026 = modelo.loc[
    test_mask
].copy()

predicciones_2026[
    "target_real"
] = y_test.values

predicciones_2026[
    "probabilidad_vulnerabilidad"
] = prob_test

predicciones_2026[
    "prediccion_vulnerabilidad"
] = pred_test

predicciones_2026.to_csv(
    SALIDAS / "predicciones_2026.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 16. IMPORTANCIA DE VARIABLES
# ============================================================

onehot = (
    preprocesador
    .named_transformers_["cat"]
    .named_steps["onehot"]
)

nombres_cat = onehot.get_feature_names_out(
    categoricas
)

nombres_variables = np.concatenate([
    nombres_cat,
    np.array(numericas)
])

importancia_df = pd.DataFrame({
    "variable": nombres_variables,
    "importancia": rf.feature_importances_
})

importancia_df = importancia_df.sort_values(
    "importancia",
    ascending=False
)

importancia_df.to_csv(
    SALIDAS / "importancia_variables_contexto.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 17. GRAFICAS
# ============================================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred_test,
    display_labels=[
        "Sin vulnerabilidad",
        "Vulnerable"
    ]
)

plt.title(
    f"Matriz de confusión 2026 — Umbral {umbral_final:.2f}"
)

plt.tight_layout()

plt.savefig(
    SALIDAS / "matriz_confusion_2026.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


RocCurveDisplay.from_predictions(
    y_test,
    prob_test,
    name="Random Forest + contexto crédito"
)

plt.title(
    "Curva ROC — 2026"
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    SALIDAS / "curva_roc_2026.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


PrecisionRecallDisplay.from_predictions(
    y_test,
    prob_test,
    name="Random Forest + contexto crédito"
)

plt.title(
    "Curva Precision-Recall — 2026"
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    SALIDAS / "curva_precision_recall_2026.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


top20 = importancia_df.head(
    20
).sort_values(
    "importancia"
)

plt.figure(
    figsize=(11, 8)
)

plt.barh(
    top20["variable"],
    top20["importancia"]
)

plt.title(
    "Top 20 variables — Modelo con contexto de crédito"
)

plt.xlabel(
    "Importancia"
)

plt.tight_layout()

plt.savefig(
    SALIDAS / "importancia_variables_contexto.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 18. GUARDAR MODELO
# ============================================================

modelo_guardado = {
    "preprocesador": preprocesador,
    "modelo": rf,
    "umbral": umbral_final,
    "features": features,
    "categoricas": categoricas,
    "numericas": numericas,
    "contexto_credito": contexto_credito,
    "esquema_temporal": {
        "train": [2023, 2024],
        "validacion": [2025],
        "test": [2026]
    }
}

joblib.dump(
    modelo_guardado,
    SALIDAS / "modelo_vulnerabilidad_contexto_credito.joblib"
)

print("\n============================================")
print("PROCESO COMPLETADO ✅")
print("============================================")

print("\nResultados guardados en:")
print(SALIDAS)
