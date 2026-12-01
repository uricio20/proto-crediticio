# COMPARACIÓN A/B — SIN CONTEXTO vs CON CONTEXTO
# Train 2023-2024 | Validación 2025 | Test 2026

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, fbeta_score, roc_auc_score,
    average_precision_score, confusion_matrix
)

warnings.filterwarnings("ignore")
SEMILLA = 42
np.random.seed(SEMILLA)

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO = BASE_DIR / "base_maestra_contexto_credito_vivienda_CDMX_2022_2026.csv"
SALIDAS = BASE_DIR / "comparacion_AB_contexto"
SALIDAS.mkdir(exist_ok=True)

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No encontré {ARCHIVO}. Coloca el script junto a la base integrada."
    )

print("\n=== COMPARACIÓN A/B — CONTEXTO DE CRÉDITO ===")
df = pd.read_csv(ARCHIVO, low_memory=False)
print("Base:", df.shape)

numericas_posibles = [
    "año","mes","acciones","monto","monto_promedio_accion_uma",
    "ctx_prev_credito_promedio","ctx_prev_enganche_promedio",
    "ctx_prev_saldo_promedio","ctx_prev_plazo_promedio_meses",
    "ctx_prev_cobertura_promedio_pct","ctx_prev_ratio_saldo_credito",
    "ctx_prev_ratio_enganche_credito"
]
for c in numericas_posibles:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

modelo = df.copy()
modelo = modelo[modelo["edad_rango"].notna()].copy()
modelo = modelo[~modelo["edad_rango"].astype(str).str.strip().isin(["","nan","No disponible"])].copy()
modelo = modelo[modelo["ingresos_rango"].notna()].copy()
modelo = modelo[~modelo["ingresos_rango"].astype(str).str.strip().isin(["","nan","No disponible"])].copy()
modelo = modelo[modelo["acciones"] > 0].copy()

modelo["target_vulnerable"] = (
    (modelo["ingresos_rango"] == "2.6 o menos") |
    (modelo["edad_rango"] == "60 o más")
).astype(int)

modelo["monto_por_accion"] = modelo["monto"] / modelo["acciones"]
modelo.replace([np.inf, -np.inf], np.nan, inplace=True)

categoricas = ["municipio","organismo","modalidad","destino","tipo"]
numericas_base = ["mes","acciones","monto","monto_promedio_accion_uma","monto_por_accion"]
contexto = [
    "ctx_prev_credito_promedio",
    "ctx_prev_enganche_promedio",
    "ctx_prev_saldo_promedio",
    "ctx_prev_plazo_promedio_meses",
    "ctx_prev_cobertura_promedio_pct",
    "ctx_prev_ratio_saldo_credito",
    "ctx_prev_ratio_enganche_credito"
]

features_A = categoricas + numericas_base
features_B = categoricas + numericas_base + contexto

for nombre, feats in {"A":features_A, "B":features_B}.items():
    faltan = [c for c in feats if c not in modelo.columns]
    if faltan:
        raise ValueError(f"Modelo {nombre}: faltan columnas {faltan}")

train_mask = modelo["año"].isin([2023, 2024])
val_mask = modelo["año"] == 2025
test_mask = modelo["año"] == 2026

y_train = modelo.loc[train_mask, "target_vulnerable"].copy()
y_val = modelo.loc[val_mask, "target_vulnerable"].copy()
y_test = modelo.loc[test_mask, "target_vulnerable"].copy()

print("\nTrain 2023-2024:", train_mask.sum())
print("Validación 2025:", val_mask.sum())
print("Test 2026:", test_mask.sum())

anios_train = modelo.loc[train_mask, "año"].values
pesos_train = np.where(anios_train == 2024, 1.15, 1.00)

def seleccionar_umbral(y_real, prob):
    filas = []
    for u in np.arange(0.10, 0.61, 0.01):
        pred = (prob >= u).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_real, pred, labels=[0,1]).ravel()
        fpr = fp/(fp+tn) if (fp+tn) > 0 else np.nan
        filas.append({
            "Umbral":u,
            "Precision":precision_score(y_real,pred,zero_division=0),
            "Recall":recall_score(y_real,pred,zero_division=0),
            "F1":f1_score(y_real,pred,zero_division=0),
            "F0.5":fbeta_score(y_real,pred,beta=0.5,zero_division=0),
            "FPR":fpr
        })
    tabla = pd.DataFrame(filas)
    cand = tabla[(tabla["Precision"] >= 0.36) & (tabla["Recall"] >= 0.50)].copy()
    if len(cand) == 0:
        cand = tabla[tabla["Recall"] >= 0.50].copy()
    mejor = cand.loc[cand["F0.5"].idxmax()]
    return float(mejor["Umbral"]), mejor, tabla

def ejecutar(nombre, features, numericas):
    print("\n" + "="*55)
    print(nombre)
    print("="*55)

    X = modelo[features].copy()
    X_train = X.loc[train_mask]
    X_val = X.loc[val_mask]
    X_test = X.loc[test_mask]

    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore"))
        ]), categoricas),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median"))
        ]), numericas)
    ])

    Xt = prep.fit_transform(X_train)
    Xv = prep.transform(X_val)
    Xs = prep.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight=None,
        random_state=SEMILLA,
        n_jobs=-1
    )
    rf.fit(Xt, y_train, sample_weight=pesos_train)

    prob_val = rf.predict_proba(Xv)[:,1]
    u, mejor, tabla_u = seleccionar_umbral(y_val, prob_val)
    tabla_u.to_csv(SALIDAS / f"umbrales_{nombre}.csv", index=False, encoding="utf-8-sig")

    prob_test = rf.predict_proba(Xs)[:,1]
    pred_test = (prob_test >= u).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0,1]).ravel()
    fpr = fp/(fp+tn) if (fp+tn) > 0 else np.nan

    res = {
        "Modelo":nombre,
        "Variables":len(features),
        "Umbral":u,
        "Accuracy":accuracy_score(y_test,pred_test),
        "Balanced Accuracy":balanced_accuracy_score(y_test,pred_test),
        "Precision":precision_score(y_test,pred_test,zero_division=0),
        "Recall":recall_score(y_test,pred_test,zero_division=0),
        "F1":f1_score(y_test,pred_test,zero_division=0),
        "F0.5":fbeta_score(y_test,pred_test,beta=0.5,zero_division=0),
        "ROC-AUC":roc_auc_score(y_test,prob_test),
        "PR-AUC":average_precision_score(y_test,prob_test),
        "FPR":fpr,
        "TN":tn,"FP":fp,"FN":fn,"TP":tp
    }

    print("\nValidación 2025 — umbral elegido:", round(u,3))
    print(mejor.round(4).to_string())
    print("\nTest 2026:")
    for k in ["Accuracy","Balanced Accuracy","Precision","Recall","F1","F0.5","ROC-AUC","PR-AUC","FPR"]:
        print(f"{k}: {res[k]:.4f}")
    print(f"TN={tn} | FP={fp} | FN={fn} | TP={tp}")

    return res

A = ejecutar("A_Sin_contexto", features_A, numericas_base)
B = ejecutar("B_Con_contexto", features_B, numericas_base + contexto)

comparacion = pd.DataFrame([A,B])
metricas = ["Accuracy","Balanced Accuracy","Precision","Recall","F1","F0.5","ROC-AUC","PR-AUC","FPR"]

print("\n" + "="*70)
print("COMPARACIÓN FINAL A/B — TEST 2026")
print("="*70)
print(comparacion[["Modelo","Umbral"] + metricas].round(4).to_string(index=False))

deltas = []
for m in metricas:
    va = float(A[m]); vb = float(B[m])
    if m == "FPR":
        ganador = "B_Con_contexto" if vb < va else ("A_Sin_contexto" if va < vb else "Empate")
    else:
        ganador = "B_Con_contexto" if vb > va else ("A_Sin_contexto" if va > vb else "Empate")
    deltas.append({
        "Métrica":m,
        "A_Sin_contexto":va,
        "B_Con_contexto":vb,
        "Delta_B_menos_A":vb-va,
        "Ganador":ganador
    })

tabla_deltas = pd.DataFrame(deltas)
print("\nDeltas B - A:")
print(tabla_deltas.round(4).to_string(index=False))

comparacion.to_csv(SALIDAS / "comparacion_modelos_AB_2026.csv", index=False, encoding="utf-8-sig")
tabla_deltas.to_csv(SALIDAS / "deltas_modelos_AB_2026.csv", index=False, encoding="utf-8-sig")

plot_df = comparacion[["Modelo","Accuracy","Precision","Recall","F1","ROC-AUC","PR-AUC"]].set_index("Modelo").T
ax = plot_df.plot(kind="bar", figsize=(12,7))
plt.title("Comparación A/B — Test final 2026")
plt.ylabel("Valor de la métrica")
plt.xlabel("Métrica")
plt.ylim(0,1)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)
plt.legend(title="Modelo")
plt.tight_layout()
plt.savefig(SALIDAS / "comparacion_modelos_AB_2026.png", dpi=200, bbox_inches="tight")
plt.close()

mejoras = sum(B[m] > A[m] for m in ["Precision","Recall","F1","ROC-AUC","PR-AUC"])
fpr_mejora = B["FPR"] < A["FPR"]

print("\n" + "="*70)
print("DECISIÓN")
print("="*70)

if mejoras >= 4 and fpr_mejora:
    print("✅ El modelo CON CONTEXTO mejora de forma consistente.")
    print("Se recomienda conservar las variables contextuales.")
elif mejoras >= 3:
    print("🟡 El contexto aporta una mejora parcial.")
    print("Conviene revisar los deltas antes de decidir.")
else:
    print("⚠️ No hay evidencia suficiente de mejora por contexto.")

print("\nArchivos guardados en:")
print(SALIDAS)
print("\nProceso completado ✅")
