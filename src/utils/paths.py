from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "house_prices.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "processed_data.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
