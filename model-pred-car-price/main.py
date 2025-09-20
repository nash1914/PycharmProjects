from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import json
import uvicorn

# === 1. Inicializar API ===
app = FastAPI(title="Vehicle Price Prediction API")

# === 2. Cargar modelo entrenado ===
model = joblib.load("xgb_model_log_pipeline.pkl")

# === 3. Cargar métricas ===
with open("metrics.json", "r") as f:
    metrics = json.load(f)

rmse = metrics.get("rmse", 0)       # Error típico
error_pct = metrics.get("error_pct", 0)

# === 4. Definir esquema de entrada ===
class VehicleInput(BaseModel):
    make: str
    model: str
    year: int
    mileage: float
    engine_hp: float
    transmission: str
    fuel_type: str
    drivetrain: str
    body_type: str
    owner_count: int
    accident_history: str
    seller_type: str
    condition: str
    trim: str
    vehicle_age: int
    brand_popularity: float

# === 5. Endpoint de predicción ===
@app.post("/predict")
def predict(vehicle: VehicleInput):
    # Convertir input en DataFrame
    input_df = pd.DataFrame([vehicle.dict()])

    # Predicción central
    prediction = model.predict(input_df)[0]

    # Intervalo aceptable con base en RMSE
    lower_bound = max(prediction - rmse, 0)  # no puede ser negativo
    upper_bound = prediction + rmse

    return {
        "predicted_price": round(float(prediction), 2),
        "lower_bound": round(float(lower_bound), 2),
        "upper_bound": round(float(upper_bound), 2),
        "error_pct": round(float(error_pct), 2)
    }

# === 6. Endpoint raíz ===
@app.get("/")
def root():
    return {"message": "🚗 Vehicle Price Prediction API is running"}

# === 7. Punto de entrada ===
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
