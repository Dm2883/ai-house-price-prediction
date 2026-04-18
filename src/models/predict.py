import pickle
from pathlib import Path

import pandas as pd

from src.features.engineering import RAW_FEATURES, add_features, drop_irrelevant_features
from src.utils.logger import get_logger
from src.utils.paths import MODEL_PATH

logger = get_logger(__name__)
_model = None


def load_model():
    global _model
    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
        logger.info(f"Loading model from {MODEL_PATH}")
        with open(MODEL_PATH, "rb") as handle:
            _model = pickle.load(handle)
    return _model


def build_input_frame(payload: dict) -> pd.DataFrame:
    data = {key: payload.get(key) for key in RAW_FEATURES if key != "price"}
    input_df = pd.DataFrame([data])
    input_df = add_features(input_df)
    input_df = drop_irrelevant_features(input_df)
    return input_df


def predict(payload: dict):
    model = load_model()
    input_df = build_input_frame(payload)
    logger.info("Predicting price for new request")
    return float(model.predict(input_df)[0])
