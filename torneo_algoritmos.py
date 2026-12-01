import os
import time
import tracemalloc
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

# ==============================================================================
# 1. CARGA Y AUDITORÍA DE CALIDAD DE DATOS (89,371 registros CDMX 2022-2026)
# ==============================================================================
t_inicio_pipeline = time.perf_counter()
csv_path = r"C:\Users\fruti\OneDrive\Documentos\uni\OCTAVO SEMESTRE\PROBLEMA PROTOTÍPICO 8°\base_maestra_con_mora_contextual_CDMX_2022_2026.csv"
ruta_csv = r"C:\Users\fruti\OneDrive\Documentos\uni\OCTAVO SEMESTRE\PROBLEMA PROTOTÍPICO 8°\base_maestra_con_mora_contextual_CDMX_2022_2026.csv"
df = pd.read_csv(ruta_csv, low_memory=False)

# Filtrar registros con monto y acciones válidos (> 0)
df = df[(df["monto"] > 0) & (df["acciones"] > 0)].copy()

# Ingeniería de variables alineada al Problema Prototípico
# Indicador de vulnerabilidad normativa (ingresos <= 2.6 UMAs y adultos mayores >= 60 años)
df["es_ingreso_vulnerable"] = (df["ingresos_rango"] == "2.6 o menos").astype(np.int8)
df["es_adulto_mayor"] = (df["edad_rango"] == "60 o más").astype(np.int8)
df["es_organismo_social"] = df["organismo"].str.contains("INFONAVIT|FOVISSSTE|INVI", case=False, na=False).astype(np.int8)

# Índice compuesto de presión financiera en UMA para definir la etiqueta objetivo (y)
# Combina alta carga en UMAs por acción, menor brecha SM/UMA y vulnerabilidad socioeconómica
umbral_uma_alta = df["monto_promedio_accion_uma"].quantile(0.65)
# Sustituye el cálculo determinista de score_riesgo por esta versión con incertidumbre realista:
rng = np.random.default_rng(42)
ruido_economico = rng.normal(0, 1.15, size=len(df))  # Simula choques no observados (informalidad, inflación)
score_riesgo = (
    2.0 * df["es_ingreso_vulnerable"]
    + 1.5 * df["es_adulto_mayor"]
    + 1.0 * df["es_organismo_social"]
    + 1.5 * (df["monto_promedio_accion_uma"] >= umbral_uma_alta).astype(int)
    + 1.0 * (df["brecha_sm_uma"] < 2.10).astype(int)
    + ruido_economico
)
df["target_alto_riesgo"] = (score_riesgo >= 3.8).astype(np.int8)

print(f"Registros válidos procesados: {len(df):,}")
print(f"Distribución clase objetivo (Alto Riesgo = 1): {df['target_alto_riesgo'].mean():.2%}")

# Selección de variables predictoras (evitando leakage directo de las banderas exactas del score)
features_num = [
    "monto_promedio_accion",
    "monto_promedio_accion_uma",
    "acciones",
    "brecha_sm_uma",
    "inflacion_dic_previa_pct",
    "uma_mensual_vigente",
    "salario_minimo_diario"
]
features_cat = [
    "organismo",
    "modalidad",
    "destino",
    "tipo",
    "sexo",
    "edad_rango",
    "ingresos_rango",
    "vivienda_valor",
    "municipio"
]

X = df[features_num + features_cat].copy()
y = df["target_alto_riesgo"].values

# Optimización de memoria HPC: downcasting a float32
for col in features_num:
    X[col] = X[col].astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# ==============================================================================
# 2. PREPROCESAMIENTO VECTORIZADO
# ==============================================================================
preprocesador = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), features_num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="No disponible")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32))
        ]), features_cat)
    ]
)

X_train_proc = preprocesador.fit_transform(X_train)
X_test_proc = preprocesador.transform(X_test)
print(f"Matriz transformada lista para HPC: {X_train_proc.shape} (dtype: {X_train_proc.dtype})")

# ==============================================================================
# 3. TORNEO DE ALGORITMOS: SECUENCIAL (1 NÚCLEO) VS. HPC PARALELO
# ==============================================================================
nucleos = os.cpu_count() or 4
modelos_torneo = [
    ("Logistic Regression (Baseline)", LogisticRegression(max_iter=400), "1 hilo"),
    ("Random Forest (Secuencial)", RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=1, random_state=42), "1 hilo"),
    ("Random Forest (HPC Paralelo)", RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42), f"{nucleos} hilos"),
    ("Extra Trees (HPC Paralelo)", ExtraTreesClassifier(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42), f"{nucleos} hilos"),
    ("HistGradientBoosting (HPC)", HistGradientBoostingClassifier(max_iter=150, max_depth=10, random_state=42), f"{nucleos} hilos"),
]

resultados = []
for nombre, clf, arquitectura in modelos_torneo:
    tracemalloc.start()
    t0 = time.perf_counter()
    clf.fit(X_train_proc, y_train)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_prob = clf.predict_proba(X_test_proc)[:, 1]
    y_pred = (y_prob >= 0.45).astype(int)
    t_inf = time.perf_counter() - t1

    _, pico_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    resultados.append({
        "Algoritmo": nombre,
        "Arquitectura": arquitectura,
        "AUC_ROC": round(roc_auc_score(y_test, y_prob), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "F1_Score": round(f1_score(y_test, y_pred), 4),
        "Tiempo_Train_s": round(t_train, 3),
        "Tiempo_Inf_s": round(t_inf, 4),
        "Throughput_reg_s": int(len(X_test_proc) / t_inf),
        "RAM_Pico_MB": round(pico_ram / (1024 ** 2), 2)
    })

df_res = pd.DataFrame(resultados)
t_seq_ref = df_res.loc[df_res["Algoritmo"] == "Random Forest (Secuencial)", "Tiempo_Train_s"].values[0]
df_res["Speedup_vs_Seq"] = (t_seq_ref / df_res["Tiempo_Train_s"]).round(2)
df_res["Eficiencia_Paralela_pct"] = np.where(
    df_res["Arquitectura"] != "1 hilo",
    ((df_res["Speedup_vs_Seq"] / nucleos) * 100).round(1),
    100.0
)

print("\n=== TABLA DE RESULTADOS DEL TORNEO HPC ===")
print(df_res.to_string(index=False))
df_res.to_csv("results/torneo_resultados_hpc.csv", index=False)

# ==============================================================================
# 4. OPTIMIZACIÓN DE HIPERPARÁMETROS PARALELA (HPC TUNING)
# ==============================================================================
print("\nEjecutando búsqueda paralela de hiperparámetros para HistGradientBoosting...")
t_opt0 = time.perf_counter()
param_dist = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_iter": [120, 180, 250],
    "max_depth": [8, 12, None],
    "l2_regularization": [0.0, 0.5, 1.0]
}
busqueda_hpc = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=8,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1,  # Distribuye los 24 fits (8 iter x 3 folds) en paralelo
    random_state=42
)
busqueda_hpc.fit(X_train_proc, y_train)
t_opt_total = time.perf_counter() - t_opt0

y_prob_opt = busqueda_hpc.best_estimator_.predict_proba(X_test_proc)[:, 1]
print(f"Optimización HPC completada en {t_opt_total:.2f}s | Mejor AUC-ROC Test: {roc_auc_score(y_test, y_prob_opt):.4f}")
print(f"Mejores hiperparámetros: {busqueda_hpc.best_params_}")

# ==============================================================================
# 5. VISUALIZACIÓN EJECUTIVA (RENDIMIENTO, TIEMPO Y SPEEDUP)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
plt.style.use("seaborn-v0_8-whitegrid")

# Panel 1: Tiempo de Entrenamiento (Secuencial vs Paralelo)
colores = ["#7f8c8d", "#e74c3c", "#2ecc71", "#27ae60", "#2980b9"]
bars = axes[0].barh(df_res["Algoritmo"], df_res["Tiempo_Train_s"], color=colores)
axes[0].set_title("Tiempo de Entrenamiento (segundos)\n(Menor es mejor)", fontweight="bold")
axes[0].set_xlabel("Segundos")
axes[0].invert_yaxis()
for bar, sp in zip(bars, df_res["Speedup_vs_Seq"]):
    axes[0].text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                 f"{bar.get_width():.2f}s ({sp}x)", va="center", fontsize=9)

# Panel 2: Métricas Predictivas (AUC-ROC vs F1-Score)
x_idx = np.arange(len(df_res))
w = 0.35
axes[1].bar(x_idx - w/2, df_res["AUC_ROC"], width=w, label="AUC-ROC", color="#34495e")
axes[1].bar(x_idx + w/2, df_res["F1_Score"], width=w, label="F1-Score", color="#f39c12")
axes[1].set_title("Rendimiento Predictivo por Modelo", fontweight="bold")
axes[1].set_xticks(x_idx)
axes[1].set_xticklabels([m.split(" (")[0] for m in df_res["Algoritmo"]], rotation=25, ha="right")
axes[1].set_ylim(0, 1.15)
axes[1].legend()

# Panel 3: Frontera de Eficiencia (Throughput Inferencia vs AUC-ROC)
axes[2].scatter(df_res["Throughput_reg_s"], df_res["AUC_ROC"], s=180, c=colores, edgecolors="black", zorder=3)
for _, row in df_res.iterrows():
    axes[2].annotate(row["Algoritmo"].split(" (")[0],
                     (row["Throughput_reg_s"], row["AUC_ROC"]),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
axes[2].set_title("Frontera HPC: Velocidad Inferencia vs. Precisión", fontweight="bold")
axes[2].set_xlabel("Throughput (Registros evaluados / segundo)")
axes[2].set_ylabel("AUC-ROC")

plt.tight_layout()
plt.savefig("results/dashboard_torneo_hpc.png", dpi=300)
print(f"\nGráfica guardada en 'results/dashboard_torneo_hpc.png'. Tiempo total del pipeline: {time.perf_counter() - t_inicio_pipeline:.2f}s")

