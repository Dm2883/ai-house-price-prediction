import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_feature_names(preprocessor, numeric_features, categorical_features):
    cat_names = []
    if hasattr(preprocessor.named_transformers_["cat"], "get_feature_names_out"):
        cat_names = list(
            preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features)
        )
    else:
        cat_names = [f"{name}_{val}" for name in categorical_features for val in ["unknown"]]
    return numeric_features + cat_names


def get_importance(model, numeric_features, categorical_features):
    try:
        regressor = model.named_steps["regressor"]
        preprocessor = model.named_steps["preprocessor"]
    except Exception:
        logger.error("Unable to extract pipeline steps for explainability")
        return {}

    feature_names = build_feature_names(preprocessor, numeric_features, categorical_features)
    if hasattr(regressor, "feature_importances_"):
        values = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        values = np.abs(regressor.coef_)
    else:
        logger.warning("Model does not expose standard importance attributes")
        return {}

    return dict(zip(feature_names, values.round(4)))
