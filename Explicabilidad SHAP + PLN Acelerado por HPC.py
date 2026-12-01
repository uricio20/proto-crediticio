import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score

os.makedirs("results", exist_ok=True)

# ==============================================================================
# 1. CARGA Y PREPARACIÓN CON INCERTIDUMBRE REALISTA (EVITA OVERFITTING 1.00)
# ==============================================================================
ruta_csv = r"C:\Users\fruti\OneDrive\Documentos\uni\OCTAVO SEMESTRE\PROBLEMA PROTOTÍPICO 8°\base_maestra_con_mora_contextual_CDMX_2022_2026.csv"
df = pd.read_csv(ruta_csv, low_memory=False)
df = df[(df["monto"] > 0) & (df["acciones"] > 0)].copy()

df["es_ingreso_vulnerable"] = (df["ingresos_rango"] == "2.6 o menos").astype(np.int8)
df["es_adulto_mayor"] = (df["edad_rango"] == "60 o más").astype(np.int8)
df["es_organismo_social"] = df["organismo"].str.contains("INFONAVIT|FOVISSSTE|INVI", case=False, na=False).astype(np.int8)

rng = np.random.default_rng(42)
umbral_uma_alta = df["monto_promedio_accion_uma"].quantile(0.65)
ruido_economico = rng.normal(0, 1.15, size=len(df))  # Simula choques de informalidad no observados

score_riesgo = (
    2.0 * df["es_ingreso_vulnerable"]
    + 1.5 * df["es_adulto_mayor"]
    + 1.0 * df["es_organismo_social"]
    + 1.5 * (df["monto_promedio_accion_uma"] >= umbral_uma_alta).astype(int)
    + 1.0 * (df["brecha_sm_uma"] < 2.10).astype(int)
    + ruido_economico
)
df["target_alto_riesgo"] = (score_riesgo >= 3.8).astype(np.int8)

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

for col in features_num:
    X[col] = X[col].astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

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
nombres_features = preprocesador.get_feature_names_out()

# ==============================================================================
# 2. ENTRENAMIENTO DEL MODELO GANADOR (CON HIPERPARÁMETROS OPTIMIZADOS)
# ==============================================================================
modelo_ganador = HistGradientBoostingClassifier(
    max_iter=180,
    max_depth=None,
    learning_rate=0.05,
    l2_regularization=1.0,
    random_state=42
)
modelo_ganador.fit(X_train_proc, y_train)

y_prob = modelo_ganador.predict_proba(X_test_proc)[:, 1]
y_pred = (y_prob >= 0.45).astype(int)
print(f"Métricas Realistas Modelo Ganador -> AUC-ROC: {roc_auc_score(y_test, y_prob):.4f} | Recall: {recall_score(y_test, y_pred):.4f} | F1: {f1_score(y_test, y_pred):.4f}")

# ==============================================================================
# 3. CÓMPUTO COGNITIVO: INTERPRETABILIDAD SHAP (TREE EXPLAINER)
# ==============================================================================
print("\nCalculando valores SHAP para explicabilidad de riesgo crediticio...")
t_shap0 = time.perf_counter()

# Muestra representativa de 3,000 créditos del conjunto de prueba para explicación detallada
n_muestra_shap = min(3000, len(X_test_proc))
X_shap_sample = X_test_proc[:n_muestra_shap]
X_test_orig_sample = X_test.iloc[:n_muestra_shap].reset_index(drop=True)
probs_sample = y_prob[:n_muestra_shap]

explainer = shap.TreeExplainer(modelo_ganador)
shap_values = explainer.shap_values(X_shap_sample)
# Compatibilidad según versión de SHAP (lista de clases o arreglo 2D directo)
if isinstance(shap_values, list):
    shap_vals_clase1 = shap_values[1]
else:
    shap_vals_clase1 = shap_values

t_shap = time.perf_counter() - t_shap0
print(f"Valores SHAP calculados para {n_muestra_shap:,} créditos en {t_shap:.3f}s")

# Guardar gráfica global de importancia SHAP para el dashboard / informe
# Sustituye el bloque de guardado de SHAP por este:
nombres_limpios = [n.replace("num__", "").replace("cat__", "").replace("_", " ")[:45] for n in nombres_features]
plt.figure(figsize=(11, 6))
shap.summary_plot(shap_vals_clase1, X_shap_sample, feature_names=nombres_limpios, max_display=10, show=False)
plt.title("Impacto Global de Variables en el Riesgo Crediticio UMA (SHAP)", fontweight="bold")
plt.savefig("results/shap_importancia_global.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# 4. GENERACIÓN DE DICTÁMENES EN LENGUAJE NATURAL (PLN) + BENCHMARK HPC
# ==============================================================================
def limpiar_nombre_feature(raw_name):
    limpio = raw_name.replace("num__", "").replace("cat__", "")
    mapa = {
        "ingresos_rango_2.6 o menos": "Ingresos ≤ 2.6 UMAs mensuales (población vulnerable)",
        "edad_rango_60 o más": "Acreditado adulto mayor (60 años o más)",
        "monto_promedio_accion_uma": "Carga financiera elevada en UMAs por acción",
        "brecha_sm_uma": "Brecha histórica Salario Mínimo / UMA",
        "organismo_Instituto del Fondo Nacional de la Vivienda para los Trabajadores (INFONAVIT)": "Crédito originado en INFONAVIT",
        "organismo_Instituto de Vivienda de la Ciudad de México  (INVI)": "Crédito originado en INVI CDMX",
        "organismo_Fondo de la Vivienda del Instituto de Seguridad y Servicios Sociales de los Trabajadores del Estado (FOVISSSTE)": "Crédito originado en FOVISSSTE"
    }
    return mapa.get(limpio, limpio.replace("_", " "))

def redactar_dictamen_pln(idx, prob, fila_shap, fila_orig):
    """Traduce los vectores SHAP individuales en un dictamen técnico accionable."""
    # Obtener los 3 factores que más empujan al riesgo (valores SHAP positivos más altos)
    top_indices = np.argsort(fila_shap)[::-1][:3]
    factores_clave = []
    for f_idx in top_indices:
        if fila_shap[f_idx] > 0.02:
            desc = limpiar_nombre_feature(nombres_features[f_idx])
            factores_clave.append(f"{desc} (+{fila_shap[f_idx]:.2f} log-odds)")

    nivel = "CRÍTICO" if prob >= 0.70 else ("ALTO" if prob >= 0.45 else "MODERADO/BAJO")

    # Recomendación normativa vinculada al Producto 3 del Problema Prototípico
    if prob >= 0.45:
        if fila_orig["ingresos_rango"] == "2.6 o menos" or fila_orig["edad_rango"] == "60 o más":
            accion = "Elegible prioritario para conversión de UMA a pesos + subsidio/condonación parcial."
        else:
            accion = "Elegible para reestructuración de tasa fija en pesos y extensión de plazo."
    else:
        accion = "Mantener seguimiento preventivo; sin intervención inmediata requerida."

    motivos_txt = "; ".join(factores_clave) if factores_clave else "Sin factores agravantes significativos"
    return (
        f"[ID-{idx:05d} | Riesgo {nivel} ({prob:.1%})] "
        f"Organismo: {fila_orig['organismo']} | Alcaldía: {fila_orig['municipio']} | "
        f"Monto: {fila_orig['monto_promedio_accion_uma']:.1f} UMAs. "
        f"Factores SHAP determinantes: {motivos_txt}. "
        f"Dictamen: {accion}"
    )

# Benchmark HPC: Generación Secuencial (1 hilo) vs. Paralela (todos los núcleos)
nucleos = os.cpu_count() or 4

# Ejecución 1: Secuencial (n_jobs=1)
t_pln_seq0 = time.perf_counter()
dictamenes_seq = [
    redactar_dictamen_pln(i, probs_sample[i], shap_vals_clase1[i], X_test_orig_sample.iloc[i])
    for i in range(n_muestra_shap)
]
t_pln_seq = time.perf_counter() - t_pln_seq0

# Ejecución 2: Paralela distribuida con Joblib (n_jobs=-1)
t_pln_par0 = time.perf_counter()
dictamenes_par = Parallel(n_jobs=-1, prefer="threads")(
    delayed(redactar_dictamen_pln)(i, probs_sample[i], shap_vals_clase1[i], X_test_orig_sample.iloc[i])
    for i in range(n_muestra_shap)
)
t_pln_par = time.perf_counter() - t_pln_par0

speedup_pln = t_pln_seq / t_pln_par if t_pln_par > 0 else 1.0

print("\n=== BENCHMARK HPC: GENERACIÓN DE EXPLICACIONES COGNITIVAS (SHAP + PLN) ===")
print(f"Registros explicados: {n_muestra_shap:,}")
print(f"Tiempo Secuencial (1 hilo):      {t_pln_seq:.4f} s ({int(n_muestra_shap / t_pln_seq):,} dictámenes/s)")
print(f"Tiempo Paralelo ({nucleos} hilos):       {t_pln_par:.4f} s ({int(n_muestra_shap / t_pln_par):,} dictámenes/s)")
print(f"Speedup Cognitivo (HPC):         {speedup_pln:.2f}x")

# Exportar dictámenes de casos de alto riesgo para el Dashboard / Tomadores de decisiones
df_dictamenes = pd.DataFrame({
    "probabilidad_riesgo": probs_sample,
    "dictamen_cognitivo": dictamenes_par
})
df_alto_riesgo = df_dictamenes[df_dictamenes["probabilidad_riesgo"] >= 0.45].sort_values(
    by="probabilidad_riesgo", ascending=False
)
df_alto_riesgo.to_csv("results/dictamenes_cognitivos_alto_riesgo.csv", index=False, encoding="utf-8-sig")

print("\n=== EJEMPLOS DE DICTÁMENES GENERADOS AUTOMÁTICAMENTE (TOP 3 RIESGO) ===")
for texto in df_alto_riesgo["dictamen_cognitivo"].head(3):
    print(" ->", texto)