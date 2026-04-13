from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np

class IrisFeatures(BaseModel):
    features: list = Field(..., example=[5.1, 3.5, 1.4, 0.2])

app = FastAPI(title="ML API for Iris Classification")

# Загрузка модели при старте
try:
    model = joblib.load("model.joblib")
    print("Model loaded successfully")
except Exception as e:
    model = None
    print(f"Failed to load model: {e}")

@app.get("/")
def root():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    input_array = np.array(features.features).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    species = {0: "setosa", 1: "versicolor", 2: "virginica"}
    return {"prediction": int(prediction), "species": species[prediction]}