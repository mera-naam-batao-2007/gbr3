
from fastapi import FastAPI, Header, HTTPException
import joblib
import os

# Load model
gbr = joblib.load("gbr.model.pkl")

# API Key for security (best practice is to use environment variables)
API_KEY = "your-secret-key" 
# In a real deployment, use: API_KEY = os.getenv("API_KEY")

app = FastAPI(title="Crop Yield Prediction API")

@app.get("/")
def root():
    return {"message": "Welcome to Crop Yield Prediction API!"}

@app.post("/predict")
def predict(features: list, x_api_key: str = Header(None)):
    # Check API Key
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    # model expects 2D array
    prediction = gbr.predict([features])
    
    return {"prediction": float(prediction[0])}
