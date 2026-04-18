import pandas as pd
from src.utils.logger import get_logger
from src.utils.paths import RAW_DATA_PATH, PROCESSED_DATA_PATH
from src.features.engineering import add_features, drop_irrelevant_features, RAW_FEATURES

logger = get_logger(__name__)


def load_raw_data(path: str = None) -> pd.DataFrame:
    path = RAW_DATA_PATH if path is None else path
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    logger.info("Cleaning data: filling missing values and normalizing text")
    numeric_columns = ["sqft_living", "bedrooms", "bathrooms", "floors", "yr_built", "latitude", "longitude", "price"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    df["condition"] = df["condition"].fillna(df["condition"].mode().iloc[0]).astype(int)
    df["grade"] = df["grade"].fillna(df["grade"].mode().iloc[0]).astype(int)
    df["zipcode"] = df["zipcode"].fillna(df["zipcode"].mode().iloc[0]).astype(int)
    df = df[df["sqft_living"] > 0]
    return df


def prepare_data(path: str = None) -> pd.DataFrame:
    df = load_raw_data(path)
    df = clean_data(df)
    df = add_features(df)
    df = drop_irrelevant_features(df)
    if PROCESSED_DATA_PATH.parent.exists():
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Processed data written to {PROCESSED_DATA_PATH}")
    return df


def load_processed_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        return prepare_data()
    logger.info(f"Loading processed data from {PROCESSED_DATA_PATH}")
    return pd.read_csv(PROCESSED_DATA_PATH)
