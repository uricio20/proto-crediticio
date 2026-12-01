import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

archivo = (
    BASE_DIR
    / "optimizacion_umbral_contexto"
    / "modelo_vulnerabilidad_definitivo.joblib"
)

modelo = joblib.load(archivo)

# Umbral definitivo
modelo["umbral"] = 0.26

salida = (
    BASE_DIR
    / "optimizacion_umbral_contexto"
    / "modelo_vulnerabilidad_FINAL.joblib"
)

joblib.dump(
    modelo,
    salida
)

print("Modelo definitivo guardado ✅")
print("Umbral:", modelo["umbral"])
print("Archivo:", salida)