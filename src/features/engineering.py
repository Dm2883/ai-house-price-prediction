import pandas as pd

NUMERIC_FEATURES = [
    "sqft_living",
    "bedrooms",
    "bathrooms",
    "floors",
    "house_age",
    "sqft_per_room",
    "latitude",
    "longitude",
    "location_score",
]
CATEGORICAL_FEATURES = ["condition", "grade", "zipcode"]
TARGET_FEATURE = "price"
RAW_FEATURES = [
    "sqft_living",
    "bedrooms",
    "bathrooms",
    "floors",
    "condition",
    "grade",
    "yr_built",
    "latitude",
    "longitude",
    "zipcode",
    "price",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sqft_per_room"] = df["sqft_living"] / df["bedrooms"].replace(0, 1)
    df["house_age"] = 2025 - df["yr_built"]
    location_diff = (
        (df["latitude"] - df["latitude"].mean()).abs()
        + (df["longitude"] - df["longitude"].mean()).abs()
    )
    max_diff = location_diff.max()
    if max_diff == 0:
        df["location_score"] = 3.0
    else:
        df["location_score"] = 5 - (location_diff / max_diff * 4)
    df["location_score"] = df["location_score"].round(2).clip(1, 5)
    if "price" in df.columns:
        df["price_per_sqft"] = df["price"] / df["sqft_living"].replace(0, 1)
    return df


def drop_irrelevant_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["yr_built"], errors="ignore")


def select_features(df: pd.DataFrame):
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return df[features], df[TARGET_FEATURE]
