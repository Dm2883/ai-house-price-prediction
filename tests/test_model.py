from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.models.predict import load_model, predict


def test_model_predicts():
    model = load_model()
    payload = {
        "sqft_living": 1500,
        "bedrooms": 3,
        "bathrooms": 2.0,
        "floors": 1.0,
        "condition": 3,
        "grade": 7,
        "yr_built": 2005,
        "latitude": 47.61,
        "longitude": -122.33,
        "zipcode": 98101,
    }
    prediction = predict(payload)
    assert isinstance(prediction, float)
    assert prediction > 0
