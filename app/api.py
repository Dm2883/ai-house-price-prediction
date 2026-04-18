from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict import predict

app = FastAPI(
    title="House Price Prediction API",
    description="REST endpoint for house price prediction powered by the production-grade model.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    sqft_living: float = Field(..., gt=0, description="Living area in square feet")
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=0.5, le=10, description="Number of bathrooms")
    floors: float = Field(..., ge=1, le=3, description="Number of floors")
    condition: int = Field(..., ge=1, le=5, description="Condition rating")
    grade: int = Field(..., ge=1, le=13, description="Construction quality grade")
    yr_built: int = Field(..., ge=1900, le=2025, description="Year built")
    latitude: float = Field(..., description="Latitude coordinate")
    longitude: float = Field(..., description="Longitude coordinate")
    zipcode: int = Field(..., description="Zip code region")


class PredictResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"


@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running."}


@app.post("/predict", response_model=PredictResponse)
def predict_price(payload: PredictRequest):
    try:
        prediction = predict(payload.dict())
        return PredictResponse(predicted_price=round(prediction, 2))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
